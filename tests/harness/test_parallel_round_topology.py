"""Unit and contract tests for single-group ``device_groups`` placement in parallel rounds."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import pytest

from inferrsi.harness.executor.confinement import FixtureBackend
from inferrsi.harness.executor.device_lease import DeviceLease
from inferrsi.harness.manager import (
    close_parallel_round,
    prepare_parallel_round,
    serve_parallel_ticket,
    submit_parallel_ticket,
)
from inferrsi.harness.manager._parallel_round import (
    RoundPlanError,
    _hold_devices_for_ticket,
    _validate_device_groups,
    hold_devices,
    hold_replica_groups,
    replay_joint_close_evidence,
)

WHEN = datetime(2026, 10, 30, tzinfo=timezone.utc)
BENCH = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "value = float(Path('knobs/a.txt').read_text())\n"
    "body = {'metrics': {'latency_ms': value}, 'synthetic': True}\n"
    "Path(sys.argv[1]).write_text(json.dumps(body))\n"
)

requires_posix_round_storage = pytest.mark.skipif(
    os.name != "posix",
    reason="Round storage requires POSIX directory descriptors and executable bits",
)


def _tree(root: Path, knob: str) -> None:
    (root / "knobs").mkdir(parents=True)
    (root / "knobs" / "a.txt").write_text(knob, encoding="utf-8")
    (root / "knobs" / "b.txt").write_text("10", encoding="utf-8")
    (root / "bench.py").write_text(BENCH, encoding="utf-8")


def _spec(**overrides) -> dict:
    lanes = overrides.pop(
        "lanes",
        [
            {
                "id": "L1",
                "entry": "D-01",
                "plane": "infra",
                "globs": ["knobs/a.txt"],
                "cap": 2,
                "per_attempt_worst_case": 1,
                "deadline_utc": "2099-01-01T00:00:00+00:00",
                "device_count": 2,
            },
            {
                "id": "L2",
                "entry": "D-02",
                "plane": "harness",
                "globs": ["knobs/b.txt"],
                "cap": 2,
                "per_attempt_worst_case": 1,
                "deadline_utc": "2099-01-01T00:00:00+00:00",
                "device_count": 2,
            },
        ],
    )
    spec = {
        "round_id": "r-topo",
        "device_ids": ["0", "1", "2", "3"],
        "metric": {"name": "latency_ms", "better": "lower"},
        "incumbent_id": "fixture-incumbent",
        "protected": ["bench.py"],
        "build": [sys.executable, "-c", "open('build-stamp','w').write('ok')"],
        "trial": [sys.executable, "bench.py", "{result}"],
        "lanes": lanes,
    }
    spec.update(overrides)
    return spec


def _make_assess(spec):
    def assess(baseline, candidate, validation, integrity, error):
        del validation, integrity
        baseline_values = [row["metric"] for row in baseline if row.get("metric") is not None]
        candidate_values = [row["metric"] for row in candidate if row.get("metric") is not None]
        if error or not baseline_values or not candidate_values:
            return {
                "verdict": "INCONCLUSIVE",
                "improvement_pct": None,
                "reasons": [error or "missing metric"],
                "baseline": {"median": None, "values": baseline_values},
                "candidate": {"median": None, "values": candidate_values},
            }
        baseline_median = median(baseline_values)
        candidate_median = median(candidate_values)
        if spec.direction == "minimize":
            improvement = (baseline_median - candidate_median) / baseline_median * 100.0
        else:
            improvement = (candidate_median - baseline_median) / baseline_median * 100.0
        verdict = "PASS" if improvement >= spec.min_improvement_pct else "FAIL"
        return {
            "verdict": verdict,
            "improvement_pct": improvement,
            "reasons": [],
            "baseline": {"median": baseline_median, "values": baseline_values},
            "candidate": {"median": candidate_median, "values": candidate_values},
        }

    return assess


def _noop_qualify(*, count: int, device_model: str) -> None:
    del count, device_model


def _assert_all_free(round_dir: Path, device_ids: list[str]) -> None:
    leases = DeviceLease(round_dir / "leases")
    acquired = [leases.acquire(device) for device in device_ids]
    for lease in acquired:
        lease.release()


def _release_all(held: list[tuple[str, object]]) -> None:
    for _device, lease in held:
        lease.release()


@requires_posix_round_storage
def test_omitted_device_groups_preserves_byte_identical_plan_and_digest(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    base_spec = _spec()

    dir_omitted = tmp_path / "round-omitted"
    dir_spec_none = tmp_path / "round-spec-none"
    dir_arg_none = tmp_path / "round-arg-none"
    dir_spec_groups = tmp_path / "round-spec-groups"
    dir_arg_groups = tmp_path / "round-arg-groups"

    plan_omitted = prepare_parallel_round(base_spec, incumbent, dir_omitted)
    with pytest.raises(RoundPlanError, match="device_groups"):
        prepare_parallel_round({**base_spec, "device_groups": None}, incumbent, dir_spec_none)
    assert not (dir_spec_none / "round-plan.json").exists()

    plan_arg_none = prepare_parallel_round(
        base_spec, incumbent, dir_arg_none, device_groups=None
    )

    assert "device_groups" not in plan_omitted
    assert "device_groups" not in plan_arg_none
    assert plan_omitted["round_digest"] == plan_arg_none["round_digest"]

    omitted_bytes = (dir_omitted / "round-plan.json").read_bytes()
    assert (dir_arg_none / "round-plan.json").read_bytes() == omitted_bytes

    groups = [["0", "1"], ["2", "3"]]
    plan_spec_groups = prepare_parallel_round(
        {**base_spec, "device_groups": groups}, incumbent, dir_spec_groups
    )
    plan_arg_groups = prepare_parallel_round(
        base_spec, incumbent, dir_arg_groups, device_groups=groups
    )
    groups[0].append("mutated")

    assert plan_spec_groups["device_groups"] == [["0", "1"], ["2", "3"]]
    assert plan_arg_groups["device_groups"] == [["0", "1"], ["2", "3"]]
    assert plan_spec_groups["round_digest"] == plan_arg_groups["round_digest"]
    assert (dir_spec_groups / "round-plan.json").read_bytes() == (
        dir_arg_groups / "round-plan.json"
    ).read_bytes()
    assert plan_spec_groups["round_digest"] != plan_omitted["round_digest"]

    with pytest.raises(RoundPlanError, match="conflict"):
        prepare_parallel_round(
            {**base_spec, "device_groups": [["0", "1"], ["2", "3"]]},
            incumbent,
            tmp_path / "round-conflict",
            device_groups=[["2", "3"], ["0", "1"]],
        )


def test_hold_devices_places_first_fit_in_declared_group_order(tmp_path):
    devices = ["0", "1", "2", "3", "4", "5", "6", "7"]
    groups = [["0", "1", "2", "3"], ["4", "5", "6", "7"]]
    plan = {"device_ids": devices, "device_groups": groups}
    leases = DeviceLease(tmp_path / "leases")

    # Group 0 has one busy device -> skip group 0 and take group 1 cleanly.
    with leases.acquire("0"):
        held = hold_devices(tmp_path, plan, 4)
        assert held is not None
        assert [device for device, _lease in held] == ["4", "5", "6", "7"]
        _release_all(held)
    _assert_all_free(tmp_path, devices)

    # Declared group order and within-group order take precedence over device_ids order.
    reordered = {
        "device_ids": devices,
        "device_groups": [["7", "6", "5", "4"], ["3", "2", "1", "0"]],
    }
    held = hold_devices(tmp_path, reordered, 2)
    assert held is not None
    assert [device for device, _lease in held] == ["7", "6"]
    _release_all(held)
    _assert_all_free(tmp_path, devices)

    # Non-contiguous free devices inside the same group satisfy single-group placement.
    with leases.acquire("0"), leases.acquire("2"):
        held_sparse = hold_devices(tmp_path, plan, 2)
        assert held_sparse is not None
        assert [device for device, _lease in held_sparse] == ["1", "3"]
        _release_all(held_sparse)
    _assert_all_free(tmp_path, devices)

    # Asymmetric groups skip groups smaller than count and return None when count > max group.
    asymmetric = {
        "device_ids": ["0", "1", "2", "3", "4", "5"],
        "device_groups": [["0", "1"], ["2", "3", "4", "5"]],
    }
    held_three = hold_devices(tmp_path, asymmetric, 3)
    assert held_three is not None
    assert [device for device, _lease in held_three] == ["2", "3", "4"]
    _release_all(held_three)

    oversized_dir = tmp_path / "oversized"
    assert hold_devices(oversized_dir, asymmetric, 5) is None
    assert not (oversized_dir / "leases").exists()


def test_hold_devices_queues_without_leaks_when_free_devices_only_span_groups(tmp_path):
    devices = ["0", "1", "2", "3", "4", "5", "6", "7"]
    groups = [["0", "1", "2", "3"], ["4", "5", "6", "7"]]
    grouped_plan = {"device_ids": devices, "device_groups": groups}
    flat_plan = {"device_ids": devices}
    leases = DeviceLease(tmp_path / "leases")

    # 6 devices are free across both groups, but neither group has 4 free.
    with leases.acquire("0"), leases.acquire("4"):
        assert hold_devices(tmp_path, grouped_plan, 4) is None
        _assert_all_free(tmp_path, ["1", "2", "3", "5", "6", "7"])

        # Without device_groups, flat linear scan remains unchanged.
        flat_held = hold_devices(tmp_path, flat_plan, 4)
        assert flat_held is not None
        assert [device for device, _lease in flat_held] == ["1", "2", "3", "5"]
        _release_all(flat_held)
    _assert_all_free(tmp_path, devices)


def test_hold_devices_rolls_back_partial_group_leases_before_trying_next_group(
    tmp_path, monkeypatch
):
    devices = ["0", "1", "2", "3", "4", "5", "6", "7"]
    groups = [["0", "1", "2", "3"], ["4", "5", "6", "7"]]
    plan = {"device_ids": devices, "device_groups": groups}
    leases = DeviceLease(tmp_path / "leases")
    events: list[tuple[str, str]] = []
    real_acquire = DeviceLease.acquire

    def traced_acquire(self, device_id: str):
        events.append(("acquire", device_id))
        lock = real_acquire(self, device_id)
        real_release = lock.release

        def traced_release() -> None:
            events.append(("release", device_id))
            real_release()

        monkeypatch.setattr(lock, "release", traced_release)
        return lock

    # Holding the last device in group 0 forces partial acquisitions ("0", "1", "2")
    # that must be completely rolled back before group 1 is attempted.
    with leases.acquire("3"), leases.acquire("7"):
        monkeypatch.setattr(DeviceLease, "acquire", traced_acquire)
        assert hold_devices(tmp_path, plan, 4) is None
        monkeypatch.undo()

        # Every partial lease from group 0 was released before group 1 started.
        g1_start = events.index(("acquire", "4"))
        g0_events = events[:g1_start]
        assert ("release", "2") in g0_events
        assert ("release", "1") in g0_events
        assert ("release", "0") in g0_events

        # Rolled-back devices remain immediately acquirable by smaller requests.
        small_0 = hold_devices(tmp_path, plan, 3)
        small_1 = hold_devices(tmp_path, plan, 3)
        assert small_0 is not None and [d for d, _ in small_0] == ["0", "1", "2"]
        assert small_1 is not None and [d for d, _ in small_1] == ["4", "5", "6"]
        _release_all(small_0)
        _release_all(small_1)
    _assert_all_free(tmp_path, devices)


def test_hold_devices_rolls_back_on_acquire_io_error_and_quarantined_device(
    tmp_path, monkeypatch
):
    devices = ["0", "1", "2", "3", "4", "5", "6", "7"]
    groups = [["0", "1", "2", "3"], ["4", "5", "6", "7"]]
    plan = {"device_ids": devices, "device_groups": groups}

    # Unexpected I/O error mid-group unwinds partial group leases and propagates.
    real_acquire = DeviceLease.acquire
    failure = PermissionError("cannot lock device 2")

    def fail_on_two(self, device_id: str):
        if device_id == "2":
            raise failure
        return real_acquire(self, device_id)

    monkeypatch.setattr(DeviceLease, "acquire", fail_on_two)
    with pytest.raises(PermissionError) as raised:
        hold_devices(tmp_path, plan, 4)
    assert raised.value is failure
    monkeypatch.undo()
    _assert_all_free(tmp_path, devices)

    # Quarantined last device in group 0 rolls back partial group 0 claim and selects group 1.
    leases = DeviceLease(tmp_path / "leases")
    with leases.acquire("3"):
        leases.quarantine("3", "unreaped command")
    held = hold_devices(tmp_path, plan, 4)
    assert held is not None
    assert [device for device, _lease in held] == ["4", "5", "6", "7"]
    _release_all(held)
    _assert_all_free(tmp_path, ["0", "1", "2", "4", "5", "6", "7"])


def test_hold_replica_groups_enforces_single_group_replicas_and_zero_leaks(
    tmp_path, monkeypatch
):
    devices = ["0", "1", "2", "3", "4", "5", "6", "7"]
    groups = [["0", "1", "2", "3"], ["4", "5", "6", "7"]]
    plan = {"device_ids": devices, "device_groups": groups}
    leases = DeviceLease(tmp_path / "leases")

    # All free, group_size=2 -> four homogeneous intra-group replicas.
    all_replicas = hold_replica_groups(tmp_path, plan, 2)
    assert [[d for d, _ in replica] for replica in all_replicas] == [
        ["0", "1"],
        ["2", "3"],
        ["4", "5"],
        ["6", "7"],
    ]
    for replica in all_replicas:
        _release_all(replica)
    _assert_all_free(tmp_path, devices)

    # Busy "0" and "4" leaves 3 free per group:
    # - group_size=2 gets two intra-group replicas ["1", "2"] and ["5", "6"];
    #   leftovers "3" and "7" stay free and are never combined cross-group.
    # - group_size=4 gets zero replicas ([]) with zero leaked leases.
    with leases.acquire("0"), leases.acquire("4"):
        replicas_2 = hold_replica_groups(tmp_path, plan, 2)
        assert [[d for d, _ in replica] for replica in replicas_2] == [
            ["1", "2"],
            ["5", "6"],
        ]
        _assert_all_free(tmp_path, ["3", "7"])
        for replica in replicas_2:
            _release_all(replica)

        assert hold_replica_groups(tmp_path, plan, 4) == []
        _assert_all_free(tmp_path, ["1", "2", "3", "5", "6", "7"])

    # I/O error on a later replica group releases earlier already-acquired replica groups.
    real_acquire = DeviceLease.acquire
    failure = PermissionError("cannot lock device 6")

    def fail_on_six(self, device_id: str):
        if device_id == "6":
            raise failure
        return real_acquire(self, device_id)

    monkeypatch.setattr(DeviceLease, "acquire", fail_on_six)
    with pytest.raises(PermissionError) as raised:
        hold_replica_groups(tmp_path, plan, 4)
    assert raised.value is failure
    monkeypatch.undo()
    _assert_all_free(tmp_path, devices)


@requires_posix_round_storage
def test_serve_and_close_respect_device_groups_and_replay_unchanged(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    stamp_device = "import sys; open('build-stamp', 'w').write(sys.argv[1])"
    spec = _spec(
        device_ids=["0", "1", "2", "3", "4", "5", "6", "7"],
        device_groups=[["0", "1", "2", "3"], ["4", "5", "6", "7"]],
        build=[sys.executable, "-c", stamp_device, "{device}"],
        lanes=[
            {
                "id": "L1",
                "entry": "D-01",
                "plane": "infra",
                "globs": ["knobs/a.txt"],
                "cap": 2,
                "per_attempt_worst_case": 1,
                "deadline_utc": "2099-01-01T00:00:00+00:00",
                "device_count": 4,
            }
        ],
    )
    prepare_parallel_round(spec, incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    leases = DeviceLease(round_dir / "leases")
    # One busy device in each group -> 6 free across groups, still queued with zero leaks.
    with leases.acquire("0"), leases.acquire("4"):
        queued = serve_parallel_ticket(
            round_dir,
            ticket,
            incumbent,
            backend=FixtureBackend(),
            make_assess=_make_assess,
            qualify_devices=_noop_qualify,
            clock=lambda: WHEN,
        )
        assert queued == {"ticket": ticket, "status": "queued"}
        assert not (round_dir / "ledgers").exists()
        assert not (round_dir / "results").exists()
        _assert_all_free(round_dir, ["1", "2", "3", "5", "6", "7"])

    # Release group 1 while keeping "0" busy -> ticket runs on group 1 ["4","5","6","7"].
    with leases.acquire("0"):
        measured = serve_parallel_ticket(
            round_dir,
            ticket,
            incumbent,
            backend=FixtureBackend(),
            make_assess=_make_assess,
            qualify_devices=_noop_qualify,
            clock=lambda: WHEN,
        )
        assert measured["status"] == "measured"
        assert measured["verdict"] == "PASS"
        assert measured["devices"] == ["4", "5", "6", "7"]
        assert (round_dir / "candidates" / ticket / "build-stamp").read_text(
            encoding="utf-8"
        ) == "4,5,6,7"
        _assert_all_free(round_dir, ["1", "2", "3", "4", "5", "6", "7"])

    # Joint close also queues when free devices only span groups, then closes on group 1.
    with leases.acquire("0"), leases.acquire("4"):
        queued_close = close_parallel_round(
            round_dir,
            incumbent,
            backend=FixtureBackend(),
            make_assess=_make_assess,
            qualify_devices=_noop_qualify,
            clock=lambda: WHEN,
        )
        assert queued_close["status"] == "queued"
        assert queued_close["reason"] == "devices unavailable"
        assert not (round_dir / "close.json").exists()
        _assert_all_free(round_dir, ["1", "2", "3", "5", "6", "7"])

    with leases.acquire("0"):
        closed = close_parallel_round(
            round_dir,
            incumbent,
            backend=FixtureBackend(),
            make_assess=_make_assess,
            qualify_devices=_noop_qualify,
            clock=lambda: WHEN,
        )
        assert closed["status"] == "closed"
        assert closed["accepted"] is True
        assert closed["replicas"][0]["id"] == "g0"
        assert closed["replicas"][0]["devices"] == ["4", "5", "6", "7"]
        replayed = replay_joint_close_evidence(round_dir / "runs" / "joint-close")
        assert replayed["verdict"] == "promote"
        assert replayed["pairs"] == 1
    _assert_all_free(round_dir, ["0", "1", "2", "3", "4", "5", "6", "7"])


@pytest.mark.parametrize(
    "bad_groups",
    [
        [],
        [[]],
        [["0", "1"], []],
        "0123",
        {"g0": ["0", "1"], "g1": ["2", "3"]},
        (["0", "1"], ["2", "3"]),
        42,
        True,
        ["0", "1", "2", "3"],
        [("0", "1"), ("2", "3")],
        [None],
        [[True, "1"], ["2", "3"]],
        [[0, "1"], ["2", "3"]],
        [[None, "1"], ["2", "3"]],
        [["", "1"], ["2", "3"]],
        [["   ", "1"], ["2", "3"]],
        [["0", "0"], ["1", "2", "3"]],
        [["0", "1"], ["1", "2", "3"]],
        [["0", "1"], ["2", "3"], ["99"]],
        [["0", "1"], ["2"]],
        [["0/1", "1"], ["2", "3"]],
        [["0,1"], ["2", "3"]],
    ],
)
def test_prepare_and_validate_reject_malformed_device_groups(tmp_path, bad_groups):
    device_ids = ["0", "1", "2", "3"]
    with pytest.raises(RoundPlanError):
        _validate_device_groups(bad_groups, device_ids)
    with pytest.raises(RoundPlanError):
        prepare_parallel_round(
            _spec(device_ids=device_ids, device_groups=bad_groups),
            tmp_path / "incumbent",
            tmp_path / "round-spec",
        )
    with pytest.raises(RoundPlanError):
        prepare_parallel_round(
            _spec(device_ids=device_ids),
            tmp_path / "incumbent",
            tmp_path / "round-arg",
            device_groups=bad_groups,
        )


@requires_posix_round_storage
def test_prepare_rejects_lane_device_count_exceeding_largest_group(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    spec = _spec(
        device_ids=["0", "1", "2", "3", "4", "5", "6", "7"],
        device_groups=[["0", "1", "2", "3"], ["4", "5", "6", "7"]],
        lanes=[
            {
                "id": "L1",
                "entry": "D-01",
                "plane": "infra",
                "globs": ["knobs/a.txt"],
                "cap": 2,
                "per_attempt_worst_case": 1,
                "deadline_utc": "2099-01-01T00:00:00+00:00",
                "device_count": 5,
            }
        ],
    )
    with pytest.raises(RoundPlanError, match="device_count"):
        prepare_parallel_round(spec, incumbent, tmp_path / "round-too-wide")


@pytest.mark.parametrize(
    "tampered_groups",
    [
        None,
        [],
        [[]],
        [["0", "0"], ["1", "2", "3"]],
        [["0", "1"], ["1", "2", "3"]],
        [["0", "1"], ["2", "99"]],
        [["0", "1"], ["2"]],
        [[True, "1"], ["2", "3"]],
    ],
)
def test_hold_devices_and_hold_replica_groups_fail_closed_before_acquiring_leases(
    tmp_path, tampered_groups
):
    plan = {"device_ids": ["0", "1", "2", "3"], "device_groups": tampered_groups}
    with pytest.raises(RoundPlanError):
        hold_devices(tmp_path, plan, 2)
    with pytest.raises(RoundPlanError):
        hold_replica_groups(tmp_path, plan, 2)
    assert not (tmp_path / "leases").exists()


def test_hold_devices_fails_closed_when_device_ids_missing_or_invalid_with_groups(tmp_path):
    for bad_plan in (
        {"device_groups": [["0", "1"]]},
        {"device_ids": ["0", "0"], "device_groups": [["0"]]},
        {"device_ids": ["0", "   "], "device_groups": [["0"], ["   "]]},
    ):
        with pytest.raises(RoundPlanError):
            hold_devices(tmp_path, bad_plan, 1)
    assert not (tmp_path / "leases").exists()


@requires_posix_round_storage
@pytest.mark.parametrize(
    "tampered_groups",
    [
        None,
        [],
        [["0", "1"], ["1", "2", "3"]],
        [["0", "1"], ["2", "99"]],
        [["0"], ["1"], ["2"], ["3"]],
    ],
)
def test_tampered_round_plan_on_disk_fails_closed_on_submit_serve_and_close(
    tmp_path, tampered_groups
):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare_parallel_round(
        _spec(device_groups=[["0", "1"], ["2", "3"]]),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    plan_path = round_dir / "round-plan.json"
    tampered = json.loads(plan_path.read_text(encoding="utf-8"))
    tampered["device_groups"] = tampered_groups
    plan_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(RoundPlanError):
        submit_parallel_ticket(round_dir, "L2", incumbent, work, now=WHEN)
    with pytest.raises(RoundPlanError):
        serve_parallel_ticket(
            round_dir,
            ticket,
            incumbent,
            backend=FixtureBackend(),
            make_assess=_make_assess,
            qualify_devices=_noop_qualify,
            clock=lambda: WHEN,
        )
    with pytest.raises(RoundPlanError):
        close_parallel_round(
            round_dir,
            incumbent,
            backend=FixtureBackend(),
            make_assess=_make_assess,
            qualify_devices=_noop_qualify,
            clock=lambda: WHEN,
        )
    assert not (round_dir / "leases").exists()
    assert not (round_dir / "lane-locks").exists()
    assert not (round_dir / "ledgers").exists()
    assert not (round_dir / "results").exists()
    assert not (round_dir / "close.json").exists()


def _prepare_grouped_qualify_round(
    tmp_path: Path,
    *,
    device_ids: list[str] | None = None,
    device_groups: list[list[str]] | None = None,
    device_count: int = 4,
) -> tuple[Path, Path, str]:
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    stamp_device = "import sys; open('build-stamp', 'w').write(sys.argv[1])"
    overrides: dict = {
        "device_ids": device_ids or ["0", "1", "2", "3", "4", "5", "6", "7"],
        "device_model": "MODEL-A",
        "build": [sys.executable, "-c", stamp_device, "{device}"],
        "lanes": [
            {
                "id": "L1",
                "entry": "D-01",
                "plane": "infra",
                "globs": ["knobs/a.txt"],
                "cap": 2,
                "per_attempt_worst_case": 1,
                "deadline_utc": "2099-01-01T00:00:00+00:00",
                "device_count": device_count,
            }
        ],
    }
    if device_groups is not None:
        overrides["device_groups"] = device_groups
    prepare_parallel_round(_spec(**overrides), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    return incumbent, round_dir, ticket


@requires_posix_round_storage
def test_serve_ticket_fails_over_to_next_group_when_first_group_fails_qualification(
    tmp_path, monkeypatch
):
    incumbent, round_dir, ticket = _prepare_grouped_qualify_round(
        tmp_path,
        device_groups=[["0", "1", "2", "3"], ["4", "5", "6", "7"]],
    )
    monkeypatch.delenv("CUSTOM_VISIBLE_DEVICES", raising=False)
    seen: list[tuple[int, str, str | None]] = []

    def qualify_failover(*, count: int, device_model: str) -> None:
        visible = os.environ.get("CUSTOM_VISIBLE_DEVICES")
        seen.append((count, device_model, visible))
        if visible == "0,1,2,3":
            raise ValueError("group 0 busy with external compute process")
        _assert_all_free(round_dir, ["0", "1", "2", "3"])

    measured = serve_parallel_ticket(
        round_dir,
        ticket,
        incumbent,
        backend=FixtureBackend(),
        make_assess=_make_assess,
        qualify_devices=qualify_failover,
        device_env_var="CUSTOM_VISIBLE_DEVICES",
        clock=lambda: WHEN,
    )
    assert measured["status"] == "measured"
    assert measured["verdict"] == "PASS"
    assert measured["devices"] == ["4", "5", "6", "7"]
    assert seen == [(4, "MODEL-A", "0,1,2,3"), (4, "MODEL-A", "4,5,6,7")]
    assert "CUSTOM_VISIBLE_DEVICES" not in os.environ
    assert (round_dir / "candidates" / ticket / "build-stamp").read_text(
        encoding="utf-8"
    ) == "4,5,6,7"
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1
    assert ledger["entries"][0]["phase"] == "finished"
    _assert_all_free(round_dir, ["0", "1", "2", "3", "4", "5", "6", "7"])


@requires_posix_round_storage
def test_serve_ticket_queues_when_first_group_busy_and_second_group_fails_qualification(
    tmp_path, monkeypatch
):
    incumbent, round_dir, ticket = _prepare_grouped_qualify_round(
        tmp_path,
        device_groups=[["0", "1", "2", "3"], ["4", "5", "6", "7"]],
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    leases = DeviceLease(round_dir / "leases")
    seen: list[tuple[int, str, str | None]] = []

    def fail_group_one(*, count: int, device_model: str) -> None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        seen.append((count, device_model, visible))
        raise OSError("device probe unavailable on group 1")

    with leases.acquire("0"):
        queued = serve_parallel_ticket(
            round_dir,
            ticket,
            incumbent,
            backend=FixtureBackend(),
            make_assess=_make_assess,
            qualify_devices=fail_group_one,
            clock=lambda: WHEN,
        )
        assert queued == {
            "ticket": ticket,
            "status": "queued",
            "reason": "device probe unavailable on group 1",
        }
        assert seen == [(4, "MODEL-A", "4,5,6,7")]
        assert "CUDA_VISIBLE_DEVICES" not in os.environ
        assert not (round_dir / "ledgers").exists()
        assert not (round_dir / "results").exists()
        _assert_all_free(round_dir, ["1", "2", "3", "4", "5", "6", "7"])
    _assert_all_free(round_dir, ["0", "1", "2", "3", "4", "5", "6", "7"])


@requires_posix_round_storage
def test_serve_ticket_queues_when_all_groups_fail_qualification_then_recovers(
    tmp_path, monkeypatch
):
    incumbent, round_dir, ticket = _prepare_grouped_qualify_round(
        tmp_path,
        device_groups=[["0", "1", "2", "3"], ["4", "5", "6", "7"]],
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    group_one_healthy = False
    seen: list[tuple[int, str, str | None]] = []

    def qualify_stateful(*, count: int, device_model: str) -> None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        seen.append((count, device_model, visible))
        if visible == "0,1,2,3":
            raise ValueError("group 0 busy")
        if not group_one_healthy:
            raise subprocess.SubprocessError("group 1 unhealthy")

    queued = serve_parallel_ticket(
        round_dir,
        ticket,
        incumbent,
        backend=FixtureBackend(),
        make_assess=_make_assess,
        qualify_devices=qualify_stateful,
        device_env_var="CUDA_VISIBLE_DEVICES",
        clock=lambda: WHEN,
    )
    assert queued == {
        "ticket": ticket,
        "status": "queued",
        "reason": "group 1 unhealthy",
    }
    assert seen == [(4, "MODEL-A", "0,1,2,3"), (4, "MODEL-A", "4,5,6,7")]
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert not (round_dir / "ledgers").exists()
    assert not (round_dir / "results").exists()
    _assert_all_free(round_dir, ["0", "1", "2", "3", "4", "5", "6", "7"])

    seen.clear()
    group_one_healthy = True
    measured = serve_parallel_ticket(
        round_dir,
        ticket,
        incumbent,
        backend=FixtureBackend(),
        make_assess=_make_assess,
        qualify_devices=qualify_stateful,
        device_env_var="CUDA_VISIBLE_DEVICES",
        clock=lambda: WHEN,
    )
    assert measured["status"] == "measured"
    assert measured["devices"] == ["4", "5", "6", "7"]
    assert seen == [(4, "MODEL-A", "0,1,2,3"), (4, "MODEL-A", "4,5,6,7")]
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1
    assert ledger["entries"][0]["phase"] == "finished"
    _assert_all_free(round_dir, ["0", "1", "2", "3", "4", "5", "6", "7"])


@requires_posix_round_storage
def test_legacy_plan_without_device_groups_keeps_single_qualification_attempt(
    tmp_path, monkeypatch
):
    incumbent, round_dir, ticket = _prepare_grouped_qualify_round(
        tmp_path,
        device_ids=["0", "1", "2", "3"],
        device_groups=None,
        device_count=2,
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    seen: list[tuple[int, str, str | None]] = []

    def fail_first_pair(*, count: int, device_model: str) -> None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        seen.append((count, device_model, visible))
        if visible == "0,1":
            raise ValueError("primary devices busy")

    queued = serve_parallel_ticket(
        round_dir,
        ticket,
        incumbent,
        backend=FixtureBackend(),
        make_assess=_make_assess,
        qualify_devices=fail_first_pair,
        clock=lambda: WHEN,
    )
    assert queued == {
        "ticket": ticket,
        "status": "queued",
        "reason": "primary devices busy",
    }
    assert seen == [(2, "MODEL-A", "0,1")]
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert not (round_dir / "ledgers").exists()
    assert not (round_dir / "results").exists()
    _assert_all_free(round_dir, ["0", "1", "2", "3"])


def test_hold_devices_for_ticket_fails_closed_on_tampered_groups_and_unwinds_unexpected_error(
    tmp_path,
):
    called = False

    def fail_unexpected(*, count: int, device_model: str) -> None:
        nonlocal called
        del count, device_model
        called = True
        raise RuntimeError("unexpected qualifier crash")

    tampered_dir = tmp_path / "tampered"
    tampered_plan = {
        "device_ids": ["0", "1", "2", "3"],
        "device_groups": [["0", "1"], ["1", "2", "3"]],
        "device_model": "MODEL-A",
    }
    with pytest.raises(RoundPlanError):
        _hold_devices_for_ticket(
            tampered_dir,
            tampered_plan,
            2,
            qualify_devices=fail_unexpected,
        )
    assert not called
    assert not (tampered_dir / "leases").exists()

    crash_dir = tmp_path / "crash"
    valid_plan = {
        "device_ids": ["0", "1", "2", "3"],
        "device_groups": [["0", "1"], ["2", "3"]],
        "device_model": "MODEL-A",
    }
    with pytest.raises(RuntimeError, match="unexpected qualifier crash"):
        _hold_devices_for_ticket(
            crash_dir,
            valid_plan,
            2,
            qualify_devices=fail_unexpected,
        )
    assert called
    _assert_all_free(crash_dir, ["0", "1", "2", "3"])

    asymmetric_dir = tmp_path / "asymmetric"
    asymmetric_seen: list[str | None] = []

    def qualify_asymmetric(*, count: int, device_model: str) -> None:
        del count, device_model
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        asymmetric_seen.append(visible)
        if visible == "1,2":
            raise ValueError("group 1 busy")

    held, reason = _hold_devices_for_ticket(
        asymmetric_dir,
        {
            "device_ids": ["0", "1", "2", "3", "4"],
            "device_groups": [["0"], ["1", "2"], ["3", "4"]],
            "device_model": "MODEL-A",
        },
        2,
        qualify_devices=qualify_asymmetric,
    )
    assert reason is None
    assert held is not None
    assert [device for device, _lease in held] == ["3", "4"]
    assert asymmetric_seen == ["1,2", "3,4"]
    _release_all(held)
    _assert_all_free(asymmetric_dir, ["0", "1", "2", "3", "4"])
