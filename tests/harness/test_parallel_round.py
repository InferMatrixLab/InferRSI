"""Synthetic parallel round. Latency figures here are fixture inputs, not measurements."""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

import pytest

from inferrsi.apps.workflows.parallel_round import close_round, serve_ticket
from inferrsi.harness.executor.confinement import (
    ConfinementUnavailable,
    FixtureBackend,
    UnreapedCommand,
    UnshareBackend,
    namespaces_available,
)
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.manager import (
    _parallel_round as parallel_round,
)
from inferrsi.harness.manager import (
    parallel_ticket_status as ticket_status,
)
from inferrsi.harness.manager import (
    prepare_parallel_round as prepare,
)
from inferrsi.harness.manager import (
    submit_parallel_ticket as submit,
)
from inferrsi.harness.manager._parallel_round import (
    RoundPlanError,
    _digest_at,
    _read_nofollow,
    _safe_relative_parts,
    _stream_copy,
    _ticket_metadata_path,
    _tree_digest,
    hold_devices,
    hold_replica_groups,
    materialize,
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


def _tree(root: Path, knob: str) -> None:
    (root / "knobs").mkdir(parents=True)
    (root / "knobs" / "a.txt").write_text(knob, encoding="utf-8")
    (root / "knobs" / "b.txt").write_text("10", encoding="utf-8")
    (root / "bench.py").write_text(BENCH, encoding="utf-8")


def _spec(**overrides):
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
            },
            {
                "id": "L2",
                "entry": "D-02",
                "plane": "harness",
                "globs": ["knobs/b.txt"],
                "cap": 2,
                "per_attempt_worst_case": 1,
                "deadline_utc": "2099-01-01T00:00:00+00:00",
            },
        ],
    )
    spec = {
        "round_id": "r1",
        "device_ids": ["cpu-0", "cpu-1"],
        "metric": {"name": "latency_ms", "better": "lower"},
        "incumbent_id": "fixture-incumbent",
        "protected": ["bench.py"],
        "build": [sys.executable, "-c", "open('build-stamp','w').write('ok')"],
        "trial": [sys.executable, "bench.py", "{result}"],
        "lanes": lanes,
    }
    spec.update(overrides)
    return spec


requires_posix_round_storage = pytest.mark.skipif(
    os.name != "posix",
    reason="Round storage requires POSIX directory descriptors and executable bits",
)


class TestPortableParallelRound:
    def test_prepare_rejects_bad_devices_and_metric(self, tmp_path):
        incumbent = tmp_path / "incumbent"
        devices = ([], ["cpu-0", "cpu-0"], ["a/b"], "cpu-0", ["."], [".."], ["0,1", "2"])
        for invalid in devices:
            with pytest.raises(RoundPlanError, match="device_ids"):
                prepare(_spec(device_ids=invalid), incumbent, tmp_path / "round-devices")
        for metric in (
            None,
            {"name": "latency_ms"},
            {"name": "", "better": "lower"},
            {"name": "latency_ms", "better": "faster"},
            {"name": "latency_ms", "better": ["lower"]},
        ):
            with pytest.raises(RoundPlanError, match="metric"):
                prepare(_spec(metric=metric), incumbent, tmp_path / "round-metric")

    def test_prepare_rejects_a_non_positive_minimum_pairs(self, tmp_path):
        incumbent = tmp_path / "incumbent"
        _tree(incumbent, "10")
        for value in (0, -1, True, 1.5, "1"):
            with pytest.raises(RoundPlanError, match="minimum_pairs"):
                prepare(_spec(minimum_pairs=value), incumbent, tmp_path / "round-pairs")

    def test_prepare_rejects_bad_repeats_and_timeout(self, tmp_path):
        incumbent = tmp_path / "incumbent"
        base = {"name": "latency_ms", "better": "lower"}
        for extra, message in (
            ({"repeats": 0}, "repeats"),
            ({"repeats": True}, "repeats"),
            ({"margin": 0.03}, "metric needs"),
            ({"spread": 1}, "metric needs"),
            ({"min_improvement_pct": -1}, "min_improvement_pct"),
            ({"min_improvement_pct": float("nan")}, "min_improvement_pct"),
            ({"min_improvement_pct": 10**400}, "min_improvement_pct"),
            ({"min_improvement_pct": -(10**400)}, "min_improvement_pct"),
        ):
            bad_round = tmp_path / "round-metric"
            with pytest.raises(RoundPlanError, match=message):
                prepare(_spec(metric={**base, **extra}), incumbent, bad_round)
            assert not (bad_round / "round-plan.json").exists()
            assert not (bad_round / "close.json").exists()
        for timeout in (0, -1, "30", float("inf")):
            with pytest.raises(RoundPlanError, match="command_timeout_seconds"):
                prepare(_spec(command_timeout_seconds=timeout), incumbent, tmp_path / "round-t")
        for overrides, message in (
            ({"validation": "pytest"}, "validation"),
            ({"validation": []}, "validation"),
            ({"device_model": ""}, "device_model"),
        ):
            with pytest.raises(RoundPlanError, match=message):
                prepare(_spec(**overrides), incumbent, tmp_path / "round-fields")

    def test_prepare_rejects_bad_device_paths_and_env(self, tmp_path):
        incumbent = tmp_path / "incumbent"
        device_dir = tmp_path / "dev"
        for overrides, message in (
            ({"device_paths": {"cpu-0": [str(device_dir / "a")]}}, "every device id"),
            ({"device_paths": {"cpu-0": ["dev/a"], "cpu-1": []}}, "absolute host paths"),
            ({"device_paths": {"cpu-0": ["/"], "cpu-1": []}}, "absolute host paths"),
            ({"shared_device_paths": [str(device_dir / ".." / "etc")]}, "absolute host paths"),
            ({"runtime_paths": str(tmp_path / "lib")}, "absolute host paths"),
            ({"env": {"CUDA_VISIBLE_DEVICES": 0}}, "env"),
        ):
            with pytest.raises(RoundPlanError, match=message):
                prepare(_spec(**overrides), incumbent, tmp_path / "round-paths")

    def test_ticket_status_reads_queued_and_finished_results(self, tmp_path):
        assert ticket_status(tmp_path, "t1") == {"ticket": "t1", "status": "queued"}
        receipt = {"ticket": "t1", "status": "measured"}
        results = tmp_path / "results"
        results.mkdir()
        (results / "t1.json").write_text(json.dumps(receipt), encoding="utf-8")
        assert ticket_status(tmp_path, "t1") == receipt

    def test_safe_relative_parts_accepts_canonical_and_rejects_traversal(self):
        assert _safe_relative_parts("a.txt") == ["a.txt"]
        assert _safe_relative_parts("knobs/a.txt") == ["knobs", "a.txt"]
        assert _safe_relative_parts("pkg/sub/manifest.json") == ["pkg", "sub", "manifest.json"]
        assert _safe_relative_parts(".hidden") == [".hidden"]
        assert _safe_relative_parts("a..b/c.txt") == ["a..b", "c.txt"]
        for invalid in (
            "",
            ".",
            "..",
            "../secret.txt",
            "knobs/../../secret.txt",
            "./a.txt",
            "knobs/./a.txt",
            "/etc/passwd",
            "a//b.txt",
            "a/",
            "a\\b.txt",
            "..\\secret.txt",
            "a\0b.txt",
            "knobs/a.txt\0",
            None,
            123,
            ["knobs/a.txt"],
            Path("knobs/a.txt"),
        ):
            assert _safe_relative_parts(invalid) is None

    def test_ticket_entrypoints_reject_invalid_ticket_segments(self, tmp_path):
        round_dir = tmp_path / "round"
        results = round_dir / "results"
        results.mkdir(parents=True)
        (round_dir / "round-plan.json").write_text(
            json.dumps({"round_id": "r1"}), encoding="utf-8"
        )
        valid_receipt = {"ticket": "t1", "status": "measured"}
        (results / "t1.json").write_text(json.dumps(valid_receipt), encoding="utf-8")
        assert ticket_status(round_dir, "t1") == valid_receipt
        for invalid in (
            "",
            ".",
            "..",
            "../round-plan",
            "../evil",
            "a/b",
            "/abs",
            "a\\b",
            "..\\round-plan",
            "t1\0",
            None,
            123,
        ):
            with pytest.raises(ValueError, match="single path segment"):
                ticket_status(round_dir, invalid)
            with pytest.raises(ValueError, match="single path segment"):
                parallel_round.serve_parallel_ticket(
                    round_dir,
                    invalid,
                    tmp_path / "incumbent",
                    backend=FixtureBackend(),
                    make_assess=lambda _spec: lambda *args, **kwargs: None,
                    qualify_devices=lambda **kwargs: None,
                )
        assert not (round_dir / "evil.json").exists()
        assert not (round_dir / "outbox").exists()
        assert not (round_dir / "candidates").exists()
        with pytest.raises(RoundPlanError, match="device_ids"):
            prepare(_spec(device_ids=["cpu\0-0"]), tmp_path / "incumbent", tmp_path / "round-nul")

    def test_two_acquires_do_not_share_one_device(self, tmp_path):
        lease = DeviceLease(tmp_path)
        lock_path = tmp_path / "cpu-0"
        worker = """
import sys
from pathlib import Path
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError

try:
    with DeviceLease(Path(sys.argv[1])).acquire("cpu-0"):
        print("acquired")
except LeaseError as error:
    print(error)
"""

        def probe():
            completed = subprocess.run(
                [sys.executable, "-c", worker, str(tmp_path)],
                env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2] / "src")},
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            assert completed.returncode == 0, completed.stderr
            return completed.stdout.strip()

        # A first owner can hold the OS lock while the legacy lock file is still empty.
        with lock_path.open("w+b") as holder:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(holder.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert probe() == "device busy: cpu-0"
            assert lock_path.stat().st_size == 0

        with lease.acquire("cpu-0"):
            with pytest.raises(LeaseError, match="device busy: cpu-0"):
                lease.acquire("cpu-0")
            assert probe() == "device busy: cpu-0"
            lease.acquire("cpu-1").release()
            lease.quarantine("cpu-0", "command outlived its deadline")

        marker = tmp_path / "cpu-0.quarantined"
        assert marker.read_text(encoding="utf-8") == "command outlived its deadline\n"
        assert probe() == "device quarantined: cpu-0"
        marker.unlink()
        assert probe() == "acquired"

    def test_hold_devices_releases_a_partial_claim(self, tmp_path):
        lease = DeviceLease(tmp_path / "leases")
        with lease.acquire("cpu-1"):
            assert hold_devices(tmp_path, {"device_ids": ["cpu-0", "cpu-1"]}, 2) is None
            lease.acquire("cpu-0").release()

    def test_hold_devices_rolls_back_on_acquire_error(self, tmp_path, monkeypatch):
        devices = ["cpu-0", "cpu-1", "cpu-2"]
        acquire = DeviceLease.acquire
        failure = PermissionError("cannot open the third device lock")
        held = []  # Keep the original handles alive until after the reacquire check.
        released = []

        def fail_on_third(leases, device):
            if device == devices[2]:
                raise failure
            lock = acquire(leases, device)
            held.append(lock)
            release = lock.release

            def record_release():
                released.append(device)
                release()

            monkeypatch.setattr(lock, "release", record_release)
            return lock

        monkeypatch.setattr(DeviceLease, "acquire", fail_on_third)
        with pytest.raises(PermissionError) as raised:
            hold_devices(tmp_path, {"device_ids": devices}, 3)

        assert raised.value is failure
        assert released == ["cpu-1", "cpu-0"]
        leases = DeviceLease(tmp_path / "leases")
        with acquire(leases, "cpu-0"), acquire(leases, "cpu-1"):
            pass

    def test_hold_replica_groups_releases_earlier_groups_on_a_later_lock_error(
        self, tmp_path, monkeypatch
    ):
        devices = ["cpu-0", "cpu-1", "cpu-2", "cpu-3"]
        acquire = DeviceLease.acquire
        failure = PermissionError("cannot open the fourth device lock")

        def fail_on_fourth(leases, device):
            if device == devices[3]:
                raise failure
            return acquire(leases, device)

        monkeypatch.setattr(DeviceLease, "acquire", fail_on_fourth)
        with pytest.raises(PermissionError) as raised:
            hold_replica_groups(tmp_path, {"device_ids": devices}, 2)

        assert raised.value is failure
        monkeypatch.undo()
        leases = DeviceLease(tmp_path / "leases")
        held = [leases.acquire(device) for device in devices]
        for lock in held:
            lock.release()

    def test_leases_reject_invalid_path_segments(self, tmp_path):
        lease = DeviceLease(tmp_path)
        for invalid in ("", ".", "..", "a/b", "a\\b", "a\0b"):
            with pytest.raises(LeaseError, match="single path segment"):
                lease.acquire(invalid)
            with pytest.raises(LeaseError, match="single path segment"):
                lease.quarantine(invalid, "bad identity")
        assert not list(tmp_path.iterdir())

    @pytest.mark.skipif(os.name != "nt", reason="Windows filename rules")
    def test_leases_reject_invalid_windows_path_segments(self, tmp_path):
        lease = DeviceLease(tmp_path)
        for invalid in ("C:cpu-0", "cpu-0:stream", "cpu-0.", "cpu-0 ", "cpu-*", "NUL.txt", "COM1"):
            with pytest.raises(LeaseError, match="Windows path segment"):
                lease.acquire(invalid)
            with pytest.raises(LeaseError, match="Windows path segment"):
                lease.quarantine(invalid, "bad identity")
        assert not list(tmp_path.iterdir())

    def test_leases_reject_quarantine_suffix_and_control_characters(self, tmp_path):
        lease = DeviceLease(tmp_path)
        for invalid in (
            ".quarantined",
            "gpu0.quarantined",
            "gpu0.QUARANTINED",
            "gpu0.Quarantined",
            "gpu0\n",
            "gpu0\r",
            "gpu\t0",
            "gpu\x1f0",
            "gpu\x7f0",
        ):
            with pytest.raises(LeaseError):
                lease.acquire(invalid)
            with pytest.raises(LeaseError):
                lease.quarantine(invalid, "bad identity")
            with pytest.raises(LeaseError):
                lease.protected_by(invalid, {"attempt_id": "a1"})
            with pytest.raises(LeaseError):
                with lease.guard(invalid):
                    pass
            with pytest.raises(LeaseError):
                with lease.recover(invalid, {"attempt_id": "a1"}):
                    pass
        with pytest.raises(LeaseError):
            with lease.guard_many(("gpu0", "gpu0.quarantined")):
                pass
        assert not list(tmp_path.iterdir())
        for valid in ("0", "gpu0", "GPU-1234", "0,1", "npu-0"):
            with lease.acquire(valid):
                assert (tmp_path / valid).is_file()
            with lease.guard(valid) as proof:
                assert (tmp_path / f"{valid}.quarantined").is_file()
                proof.confirm_cleanup()
            assert not (tmp_path / f"{valid}.quarantined").exists()

    def test_leases_reject_non_regular_lock_and_marker_paths(self, tmp_path):
        leases_dir = tmp_path / "leases"
        lease = DeviceLease(leases_dir)

        (leases_dir / "gpu-dir-lock").mkdir()
        with pytest.raises(LeaseError, match="regular"):
            lease.acquire("gpu-dir-lock")

        (leases_dir / "gpu-dir-marker.quarantined").mkdir()
        with pytest.raises(LeaseError, match="regular file"):
            lease.acquire("gpu-dir-marker")
        with pytest.raises(LeaseError, match="regular file"):
            lease.quarantine("gpu-dir-marker", "should fail closed")

        file_as_dir = tmp_path / "not-a-dir"
        file_as_dir.write_text("x\n", encoding="utf-8")
        with pytest.raises(LeaseError, match="non-symlink directory"):
            DeviceLease(file_as_dir)

    def test_quarantine_write_is_atomic_and_cleans_staging_on_failure(self, tmp_path, monkeypatch):
        lease = DeviceLease(tmp_path)
        lease.quarantine("gpu0", "initial reason")
        marker = tmp_path / "gpu0.quarantined"
        assert marker.read_text(encoding="utf-8") == "initial reason\n"

        def fail_replace(self, target):
            raise OSError("simulated replace failure")

        monkeypatch.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            lease.quarantine("gpu0", "replacement reason")

        assert marker.read_text(encoding="utf-8") == "initial reason\n"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["gpu0.quarantined"]


@requires_posix_round_storage
def test_leases_reject_symlink_directory_lock_and_marker_paths(tmp_path):
    real_leases = tmp_path / "real-leases"
    real_leases.mkdir()
    symlink_leases = tmp_path / "symlink-leases"
    symlink_leases.symlink_to(real_leases, target_is_directory=True)
    with pytest.raises(LeaseError, match="non-symlink directory"):
        DeviceLease(symlink_leases)

    leases_dir = tmp_path / "leases"
    outside_live = tmp_path / "outside-live.txt"
    outside_live.write_text("original\n", encoding="utf-8")
    outside_missing = tmp_path / "outside-missing.txt"
    lease = DeviceLease(leases_dir)

    (leases_dir / "gpu-live-lock").symlink_to(outside_live)
    with pytest.raises(LeaseError, match="symlink"):
        lease.acquire("gpu-live-lock")
    assert outside_live.read_text(encoding="utf-8") == "original\n"

    (leases_dir / "gpu-dangling-lock").symlink_to(outside_missing)
    with pytest.raises(LeaseError, match="symlink"):
        lease.acquire("gpu-dangling-lock")
    assert not outside_missing.exists()

    (leases_dir / "gpu-dangling-marker.quarantined").symlink_to(outside_missing)
    with pytest.raises(LeaseError, match="symlink"):
        lease.acquire("gpu-dangling-marker")
    with pytest.raises(LeaseError, match="symlink"):
        lease.quarantine("gpu-dangling-marker", "should fail closed")
    assert not outside_missing.exists()

    (leases_dir / "gpu-live-marker.quarantined").symlink_to(outside_live)
    with pytest.raises(LeaseError, match="symlink"):
        lease.acquire("gpu-live-marker")
    with pytest.raises(LeaseError, match="symlink"):
        lease.quarantine("gpu-live-marker", "should fail closed")
    assert outside_live.read_text(encoding="utf-8") == "original\n"

    with pytest.raises(LeaseError, match="symlink"):
        with lease.guard("gpu-guard") as proof:
            marker = leases_dir / "gpu-guard.quarantined"
            marker.unlink()
            marker.symlink_to(outside_live)
            proof.confirm_cleanup()
    assert (leases_dir / "gpu-guard.quarantined").is_symlink()
    assert outside_live.read_text(encoding="utf-8") == "original\n"

    with lease.acquire("gpu-protect") as held:
        (leases_dir / "gpu-protect.quarantined").symlink_to(outside_missing)
        with pytest.raises(LeaseError, match="symlink"):
            held.protect({"attempt_id": "a1"})
    assert not outside_missing.exists()


@requires_posix_round_storage
def test_prepare_rejects_overlapping_globs_protected_paths_and_shared_entries(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    overlap = _spec(
        lanes=[
            {
                "id": "L1",
                "entry": "D-01",
                "plane": "infra",
                "globs": ["knobs/*.txt"],
                "cap": 1,
                "per_attempt_worst_case": 1,
                "deadline_utc": "2099-01-01T00:00:00+00:00",
            },
            {
                "id": "L2",
                "entry": "D-02",
                "plane": "harness",
                "globs": ["knobs/a.txt"],
                "cap": 1,
                "per_attempt_worst_case": 1,
                "deadline_utc": "2099-01-01T00:00:00+00:00",
            },
        ]
    )
    with pytest.raises(RoundPlanError, match="overlaps"):
        prepare(overlap, incumbent, tmp_path / "round-overlap")
    protected = _spec(
        lanes=[
            {
                "id": "L1",
                "entry": "D-01",
                "plane": "infra",
                "globs": ["bench.py"],
                "cap": 1,
                "per_attempt_worst_case": 1,
                "deadline_utc": "2099-01-01T00:00:00+00:00",
            }
        ]
    )
    with pytest.raises(RoundPlanError, match="protected"):
        prepare(protected, incumbent, tmp_path / "round-protected")
    shared = _spec()
    shared["lanes"][1]["entry"] = "D-01"
    with pytest.raises(RoundPlanError, match="pursue"):
        prepare(shared, incumbent, tmp_path / "round-shared")
    many = _spec()
    many["lanes"][0]["plane"] = ["infra", "harness"]
    with pytest.raises(RoundPlanError, match="exactly one plane"):
        prepare(many, incumbent, tmp_path / "round-plane")


@requires_posix_round_storage
def test_prepare_rejects_dotted_lane_ids(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    for lane_id in (".", ".."):
        dotted = _spec()
        dotted["lanes"][0]["id"] = lane_id
        with pytest.raises(RoundPlanError, match="own id"):
            prepare(dotted, incumbent, tmp_path / "round-lane-id")


@requires_posix_round_storage
def test_prepare_records_plan_cap_and_deadline(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    plan = prepare(_spec(), incumbent, tmp_path / "round")
    written = json.loads((tmp_path / "round" / "round-plan.json").read_text(encoding="utf-8"))
    assert written["lanes"][0]["cap"] == 2
    assert written["lanes"][0]["deadline_utc"].startswith("2099-")
    assert written["round_digest"] == plan["round_digest"]
    assert len(written["round_digest"]) == 64


@requires_posix_round_storage
def test_submit_rejects_paths_outside_the_lane_and_is_idempotent(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    (work / "README").write_text("extra", encoding="utf-8")
    rejected = submit(round_dir, "L1", incumbent, work)
    assert rejected["submitted"] is False
    assert rejected["outside"] == ["README"]
    assert not (round_dir / "outbox").exists()
    (work / "README").unlink()
    first = submit(round_dir, "L1", incumbent, work)
    second = submit(round_dir, "L1", incumbent, work)
    assert first["submitted"] is True
    assert first["ticket"] == second["ticket"]


@requires_posix_round_storage
def test_submit_rejects_new_protected_and_cross_lane_owned_paths(tmp_path):
    """prepare only sees the incumbent; submit must police concrete new paths."""
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(
        _spec(
            protected=["new/protected.txt"],
            lanes=[
                {
                    "id": "L1",
                    "entry": "D-01",
                    "plane": "infra",
                    "globs": ["new/*"],
                    "cap": 2,
                    "per_attempt_worst_case": 1,
                    "deadline_utc": "2099-01-01T00:00:00+00:00",
                },
                {
                    "id": "L2",
                    "entry": "D-02",
                    "plane": "harness",
                    "globs": ["new/*.txt"],
                    "cap": 2,
                    "per_attempt_worst_case": 1,
                    "deadline_utc": "2099-01-01T00:00:00+00:00",
                },
            ],
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    shutil.copytree(incumbent, work)
    (work / "new").mkdir()
    (work / "new" / "protected.txt").write_text("x", encoding="utf-8")
    for lane_id in ("L1", "L2"):
        refused = submit(round_dir, lane_id, incumbent, work)
        assert refused["submitted"] is False
        assert refused["reason"] == "protected"
        assert refused["rejected"] == ["new/protected.txt"]
    (work / "new" / "protected.txt").unlink()
    (work / "new" / "shared.txt").write_text("y", encoding="utf-8")
    for lane_id in ("L1", "L2"):
        refused = submit(round_dir, lane_id, incumbent, work)
        assert refused["submitted"] is False
        assert refused["reason"] == "overlap"
        assert refused["rejected"] == ["new/shared.txt"]
    assert not (round_dir / "outbox").exists()


@requires_posix_round_storage
def test_serve_records_a_synthetic_gain_and_a_held_device_stays_queued(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work)["ticket"]
    leases = DeviceLease(round_dir / "leases")
    held = [leases.acquire("cpu-0"), leases.acquire("cpu-1")]
    queued = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert queued["status"] == "queued"
    assert ticket_status(round_dir, ticket)["status"] == "queued"
    assert not (round_dir / "ledgers").exists()
    for lease in held:
        lease.release()
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["synthetic"] is True
    assert measured["metric"] == "latency_ms"
    assert measured["candidate"] == 8
    assert measured["incumbent"] == 10
    assert measured["improvement_pct"] == pytest.approx(20)
    assert measured["verdict"] == "INCONCLUSIVE"
    assert (Path(measured["run_dir"]) / "evaluation.json").exists()
    assert measured["devices"] == ["cpu-0"]
    assert measured["confinement"] == "fixture"
    assert (round_dir / "candidates" / ticket / "build-stamp").read_text(encoding="utf-8") == "ok"


@requires_posix_round_storage
def test_prepare_rejects_bad_device_counts_and_lanes_that_need_more_devices(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    for count in (0, -1, True, "2"):
        spec = _spec()
        spec["lanes"][0]["device_count"] = count
        with pytest.raises(RoundPlanError, match="device_count"):
            prepare(spec, incumbent, tmp_path / "round-count")
    spec = _spec(device_ids=["0", "1", "2"])
    spec["lanes"][1]["device_count"] = 3
    with pytest.raises(RoundPlanError, match="4 devices in total"):
        prepare(spec, incumbent, tmp_path / "round-demand")
    spec["lanes"][1]["device_count"] = 2
    plan = prepare(spec, incumbent, tmp_path / "round-fits")
    assert [lane["device_count"] for lane in plan["lanes"]] == [1, 2]


@requires_posix_round_storage
def test_a_lane_needing_two_devices_waits_until_it_can_hold_both(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    stamp_device = "import sys; open('build-stamp', 'w').write(sys.argv[1])"
    spec = _spec(
        device_ids=["0", "1", "2"],
        build=[sys.executable, "-c", stamp_device, "{device}"],
    )
    spec["lanes"][0]["device_count"] = 2
    prepare(spec, incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    leases = DeviceLease(round_dir / "leases")
    held = [leases.acquire("0"), leases.acquire("1")]
    queued = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert queued["status"] == "queued"
    assert not (round_dir / "ledgers").exists()
    leases.acquire("2").release()
    held.pop().release()
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    held[0].release()
    assert measured["status"] == "measured"
    assert measured["devices"] == ["1", "2"]
    stamp = round_dir / "candidates" / ticket / "build-stamp"
    assert stamp.read_text(encoding="utf-8") == "1,2"


@requires_posix_round_storage
def test_prepare_records_execution_defaults(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    plan = prepare(_spec(), incumbent, tmp_path / "round-defaults")
    assert plan["metric"] == {
        "name": "latency_ms",
        "better": "lower",
        "repeats": 1,
        "min_improvement_pct": 0,
    }
    assert plan["validation"] is None
    assert plan["device_model"] is None
    assert plan["command_timeout_seconds"] == 30
    assert plan["minimum_pairs"] == 1


@requires_posix_round_storage
def test_serve_passes_only_the_held_device_nodes_and_env(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(
        _spec(
            build=[],
            device_paths={"cpu-0": ["/dev/fake0"], "cpu-1": ["/dev/fake1"]},
            shared_device_paths=["/dev/fakectl"],
            runtime_paths=["/opt/driver"],
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    seen = []

    class Recording:
        name = "recording"

        def run(self, argv, *args, **kwargs):
            del args
            seen.append(kwargs)
            body = {"metrics": {"latency_ms": 8 if "candidate" in argv[-1] else 10}}
            Path(argv[-1]).write_text(json.dumps(body), encoding="utf-8")
            return {"status": "completed", "stdout": "", "stderr": ""}

    with DeviceLease(round_dir / "leases").acquire("cpu-0"):
        measured = serve_ticket(round_dir, ticket, incumbent, backend=Recording(), now=WHEN)
    assert measured["devices"] == ["cpu-1"]
    assert seen[0]["devices"] == (Path("/dev/fakectl"), Path("/dev/fake1"))
    assert seen[0]["runtime"] == (Path("/opt/driver"),)
    assert seen[0]["env"] == {"CUDA_VISIBLE_DEVICES": "cpu-1"}


@requires_posix_round_storage
def test_repeats_alternate_abba_and_report_medians(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    metric = {"name": "latency_ms", "better": "lower", "repeats": 3}
    prepare(_spec(metric=metric, build=[]), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    values = {"candidate": [8, 100, 9], "baseline": [10, 10, 1000]}
    order = []

    class Recording:
        name = "recording"

        def run(self, argv, *args, **kwargs):
            del args, kwargs
            result = Path(argv[-1])
            side = result.parent.parent.name
            order.append(f"{side}-{result.parent.name}")
            body = {"metrics": {"latency_ms": values[side].pop(0)}}
            result.write_text(json.dumps(body), encoding="utf-8")
            return {"status": "completed", "stdout": "", "stderr": ""}

    measured = serve_ticket(round_dir, ticket, incumbent, backend=Recording(), now=WHEN)
    assert order == [
        "baseline-trial-001",
        "candidate-trial-001",
        "candidate-trial-002",
        "baseline-trial-002",
        "baseline-trial-003",
        "candidate-trial-003",
    ]
    assert measured["candidate_samples"] == [8, 100, 9]
    assert measured["candidate"] == 9
    assert measured["incumbent"] == 10
    assert measured["improvement_pct"] == pytest.approx(10)


@requires_posix_round_storage
def test_higher_is_better_metric_reports_gain_in_the_better_direction(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(metric={"name": "latency_ms", "better": "higher"}), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured"
    assert measured["better"] == "higher"
    assert measured["improvement_pct"] == pytest.approx(-20)


@requires_posix_round_storage
def test_serve_uses_a_free_device_and_passes_its_identity_to_the_commands(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    stamp_device = "import sys; open('build-stamp', 'w').write(sys.argv[1])"
    spec = _spec(
        device_ids=["gpu-0", "gpu-1"],
        build=[sys.executable, "-c", stamp_device, "{device}"],
    )
    prepare(spec, incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    held = DeviceLease(round_dir / "leases").acquire("gpu-0")
    try:
        measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    finally:
        held.release()
    assert measured["status"] == "measured"
    assert measured["devices"] == ["gpu-1"]
    stamp = round_dir / "candidates" / ticket / "build-stamp"
    assert stamp.read_text(encoding="utf-8") == "gpu-1"


@requires_posix_round_storage
def test_a_busy_lane_stays_queued_without_touching_its_ledger(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(device_ids=["gpu-0", "gpu-1"]), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    held = DeviceLease(round_dir / "lane-locks").acquire("L1")
    try:
        queued = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    finally:
        held.release()
    assert queued["status"] == "queued"
    assert not (round_dir / "ledgers").exists()
    assert not (round_dir / "results").exists()


@requires_posix_round_storage
def test_a_non_numeric_metric_is_an_unsettled_receipt(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    class WritesText:
        name = "text"

        def run(self, argv, *args, **kwargs):
            del args, kwargs
            if argv[-1].endswith(".json"):
                body = {"metrics": {"latency_ms": "fast"}}
                Path(argv[-1]).write_text(json.dumps(body), encoding="utf-8")
            return {"status": "completed", "stdout": "", "stderr": ""}

    result = serve_ticket(round_dir, ticket, incumbent, backend=WritesText(), now=WHEN)
    assert result["status"] == "unsettled"
    assert "must be a number" in result["reason"]
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    assert [entry["phase"] for entry in ledger["entries"]] == ["claimed"]


@requires_posix_round_storage
def test_submit_rejects_symlink_without_reading_the_target(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    canary = tmp_path / "canary.txt"
    canary.write_text("CANARY-SECRET", encoding="utf-8")
    work = tmp_path / "work"
    _tree(work, "8")
    (work / "knobs" / "a.txt").unlink()
    (work / "knobs" / "a.txt").symlink_to(canary)
    rejected = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert rejected["submitted"] is False
    assert rejected["reason"] == "symlink"
    assert rejected["ticket"] is None
    assert not (round_dir / "outbox").exists()
    assert "CANARY-SECRET" not in json.dumps(rejected)


@requires_posix_round_storage
def test_in_scope_deletion_is_rejected_before_hashing_and_serve_does_not_run(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    (work / "knobs" / "a.txt").unlink()
    rejected = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert rejected == {
        "submitted": False,
        "outside": [],
        "deleted": ["knobs/a.txt"],
        "rejected": [],
        "ticket": None,
        "reason": "deletion",
    }
    ticket = "crafted-ticket"
    overlay = round_dir / "outbox" / ticket
    overlay.mkdir(parents=True)
    _ticket_metadata_path(overlay).write_text(
        json.dumps({"ticket": ticket, "lane_id": "L1", "files": {}, "deleted": ["knobs/a.txt"]}),
        encoding="utf-8",
    )
    served = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert served["status"] == "rejected"
    assert served["reason"] == "deletion"
    assert not (round_dir / "candidates").exists()


@requires_posix_round_storage
def test_changed_root_manifest_is_the_project_file(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    (incumbent / "manifest.json").write_bytes(b'{"project":"incumbent"}\n')
    round_dir = tmp_path / "round"
    prepare(
        _spec(
            lanes=[
                {
                    "id": "L1",
                    "entry": "D-01",
                    "plane": "infra",
                    "globs": ["manifest.json"],
                    "cap": 1,
                    "per_attempt_worst_case": 1,
                    "deadline_utc": "2099-01-01T00:00:00+00:00",
                }
            ]
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _tree(work, "10")
    payload = b'{"project":"candidate"}\n'
    (work / "manifest.json").write_bytes(payload)
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    overlay = round_dir / "outbox" / ticket
    assert (overlay / "manifest.json").read_bytes() == payload
    record = json.loads(_ticket_metadata_path(overlay).read_text(encoding="utf-8"))
    assert record["ticket"] == ticket
    assert record["files"].keys() == {"manifest.json"}
    assert _ticket_metadata_path(overlay).read_bytes() != payload
    destination = tmp_path / "materialized"
    materialize(incumbent, [overlay], destination)
    assert (destination / "manifest.json").read_bytes() == payload


@requires_posix_round_storage
def test_unchanged_manifest_files_reach_the_successor(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    root_manifest = b'{"role":"root"}\n'
    nested_manifest = b'{"role":"nested"}\n'
    (incumbent / "manifest.json").write_bytes(root_manifest)
    (incumbent / "pkg").mkdir()
    (incumbent / "pkg" / "manifest.json").write_bytes(nested_manifest)
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    shutil.copytree(incumbent, work)
    (work / "knobs" / "a.txt").write_text("8", encoding="utf-8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    overlay = round_dir / "outbox" / ticket
    materialized = tmp_path / "materialized"
    materialize(incumbent, [overlay], materialized)
    assert (materialized / "knobs" / "a.txt").read_text(encoding="utf-8") == "8"
    assert (materialized / "manifest.json").read_bytes() == root_manifest
    assert (materialized / "pkg" / "manifest.json").read_bytes() == nested_manifest
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured"
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    successor = Path(closed["successor"])
    assert (successor / "knobs" / "a.txt").read_text(encoding="utf-8") == "8"
    assert (successor / "knobs" / "b.txt").read_text(encoding="utf-8") == "10"
    assert (successor / "manifest.json").read_bytes() == root_manifest
    assert (successor / "pkg" / "manifest.json").read_bytes() == nested_manifest


@requires_posix_round_storage
def test_submit_after_deadline_is_refused_on_a_fresh_read(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    spec = _spec()
    spec["lanes"][0]["deadline_utc"] = "2020-01-01T00:00:00+00:00"
    round_dir = tmp_path / "round"
    prepare(spec, incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    first = submit(round_dir, "L1", incumbent, work, now=WHEN)
    second = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert first["submitted"] is False and second["submitted"] is False
    assert "deadline" in first["reason"]
    assert not (round_dir / "outbox").exists()


@requires_posix_round_storage
def test_launch_after_deadline_cancels_before_claim(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    moments = [WHEN, WHEN, datetime(2100, 1, 1, tzinfo=timezone.utc)]

    def clock():
        return moments.pop(0) if len(moments) > 1 else moments[0]

    rejected = serve_ticket(
        round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=clock
    )
    assert rejected["status"] == "rejected"
    assert "deadline" in rejected["reason"]
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    assert ledger["entries"][-1]["phase"] == "cancelled"
    assert not (round_dir / "candidates" / ticket / "build-stamp").exists()


@requires_posix_round_storage
def test_deadline_expiring_between_build_and_candidate_stops_the_trial(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    spec = _spec()
    deadline = (WHEN + timedelta(seconds=10)).isoformat()
    for lane in spec["lanes"]:
        lane["deadline_utc"] = deadline
    round_dir = tmp_path / "round"
    prepare(spec, incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    moments = [WHEN, WHEN, WHEN, WHEN + timedelta(seconds=1), WHEN + timedelta(seconds=11)]

    def clock():
        return moments.pop(0)

    class Counting:
        name = "counting"

        def __init__(self) -> None:
            self.calls = 0

        def run(self, *args, **kwargs):
            del args, kwargs
            self.calls += 1
            return {"status": "completed", "returncode": 0, "stdout": "", "stderr": ""}

    backend = Counting()
    rejected = serve_ticket(round_dir, ticket, incumbent, backend=backend, now=WHEN, clock=clock)
    assert rejected["status"] == "unsettled"
    assert "deadline" in rejected["reason"]
    assert backend.calls == 1
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    assert [entry["phase"] for entry in ledger["entries"]] == ["claimed"]
    assert ticket_status(round_dir, ticket)["status"] == "unsettled"


@requires_posix_round_storage
def test_namespace_timeout_after_claim_is_an_unsettled_receipt(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    class TimesOut:
        name = "timeout"

        def run(self, *args, **kwargs):
            del args, kwargs
            raise subprocess.TimeoutExpired(["build"], 1)

    result = serve_ticket(round_dir, ticket, incumbent, backend=TimesOut(), now=WHEN)
    assert result["status"] == "unsettled"
    assert "timed out" in result["reason"]
    assert result["reason"].startswith("build")
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    assert [entry["phase"] for entry in ledger["entries"]] == ["claimed"]
    assert ticket_status(round_dir, ticket)["status"] == "unsettled"


@requires_posix_round_storage
def test_failure_after_claim_stays_unsettled_across_restart(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    class StopAfterClaim:
        name = "stop"

        def run(self, *args, **kwargs):
            del args, kwargs
            raise ConfinementUnavailable("stopped after claim")

    first = serve_ticket(
        round_dir, ticket, incumbent, backend=StopAfterClaim(), now=WHEN
    )
    assert first["status"] == "unsettled"
    ledger_path = round_dir / "ledgers" / "L1.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert [entry["phase"] for entry in ledger["entries"]] == ["claimed"]
    (round_dir / "results" / f"{ticket}.json").unlink()
    second = serve_ticket(
        round_dir, ticket, incumbent, backend=StopAfterClaim(), now=WHEN
    )
    assert second["status"] == "unsettled"
    reloaded = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert [entry["phase"] for entry in reloaded["entries"]] == ["claimed"]
    assert reloaded["entries"][0]["worst_case"] == ledger["entries"][0]["worst_case"]


def _one_ticket(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    return incumbent, round_dir, ticket


def _phases(round_dir):
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    return [entry["phase"] for entry in ledger["entries"]]


@requires_posix_round_storage
def test_restart_after_reserve_resumes_the_same_attempt(tmp_path, monkeypatch):
    incumbent, round_dir, ticket = _one_ticket(tmp_path)

    def crash(*args, **kwargs):
        del args, kwargs
        raise KeyboardInterrupt

    monkeypatch.setattr(parallel_round, "seconds_remaining", crash)
    with pytest.raises(KeyboardInterrupt):
        serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert _phases(round_dir) == ["reserved"]
    monkeypatch.undo()
    result = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert result["status"] == "measured"
    assert _phases(round_dir) == ["finished"]


@requires_posix_round_storage
def test_restart_after_finish_writes_a_receipt_without_rerunning(tmp_path):
    incumbent, round_dir, ticket = _one_ticket(tmp_path)
    first = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert first["status"] == "measured"
    (round_dir / "results" / f"{ticket}.json").unlink()

    class MustNotRun:
        name = "must-not-run"

        def run(self, *args, **kwargs):
            raise AssertionError("a finished attempt was launched again")

    second = serve_ticket(round_dir, ticket, incumbent, backend=MustNotRun(), now=WHEN)
    assert second["status"] == "unsettled"
    assert second["reason"] == "finished execution was not settled"
    assert _phases(round_dir) == ["finished"]


@requires_posix_round_storage
def test_a_queued_ticket_past_its_deadline_is_rejected_without_a_reservation(tmp_path):
    incumbent, round_dir, ticket = _one_ticket(tmp_path)
    leases = DeviceLease(round_dir / "leases")
    held = [leases.acquire("cpu-0"), leases.acquire("cpu-1")]
    try:
        queued = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), clock=lambda: WHEN
        )
        assert queued["status"] == "queued"
        late = datetime(2100, 1, 1, tzinfo=timezone.utc)
        rejected = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), clock=lambda: late
        )
    finally:
        for lease in held:
            lease.release()
    assert rejected["status"] == "rejected"
    assert "deadline" in rejected["reason"]
    assert ticket_status(round_dir, ticket)["status"] == "rejected"
    assert not (round_dir / "ledgers" / "L1.json").exists()


@requires_posix_round_storage
def test_an_unreaped_command_quarantines_its_device(tmp_path):
    incumbent, round_dir, ticket = _one_ticket(tmp_path)

    class Unreaped:
        name = "unreaped"

        def run(self, *args, **kwargs):
            del args, kwargs
            raise UnreapedCommand("namespace command outlived its deadline")

    result = serve_ticket(round_dir, ticket, incumbent, backend=Unreaped(), now=WHEN)
    assert result["status"] == "unsettled"
    assert result["devices"] == ["cpu-0"]
    assert (round_dir / "leases" / "cpu-0.quarantined").exists()
    with pytest.raises(LeaseError, match="quarantined"):
        DeviceLease(round_dir / "leases").acquire("cpu-0")
    plan = json.loads((round_dir / "round-plan.json").read_text(encoding="utf-8"))
    assert hold_devices(round_dir, plan, 2) is None
    held = hold_devices(round_dir, plan, 1)
    assert [device for device, _lease in held] == ["cpu-1"]
    for _device, lease in held:
        lease.release()
    (round_dir / "leases" / "cpu-0.quarantined").unlink()
    DeviceLease(round_dir / "leases").acquire("cpu-0").release()


@requires_posix_round_storage
def test_reading_a_fifo_does_not_block(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    found = []
    reader = threading.Thread(target=lambda: found.append(_read_nofollow(tmp_path, "pipe")))
    reader.daemon = True
    reader.start()
    reader.join(timeout=5)
    assert not reader.is_alive()
    assert found == [None]


@requires_posix_round_storage
def test_completed_trial_without_a_latency_file_is_unsettled(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    class CompletesWithoutResult:
        name = "empty"

        def run(self, *args, **kwargs):
            del args, kwargs
            return {"status": "completed", "stdout": "", "stderr": ""}

    result = serve_ticket(
        round_dir, ticket, incumbent, backend=CompletesWithoutResult(), now=WHEN
    )
    assert result["status"] == "unsettled"
    assert "result.json" in result["reason"]
    assert ticket_status(round_dir, ticket)["status"] == "unsettled"


def _git_tree(root: Path, knob: str) -> None:
    _tree(root, knob)
    for argv in (
        ["init", "-q"],
        ["add", "-A"],
        # The round copies .git immediately, so do not spawn detached maintenance.
        ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "maintenance.auto=false",
         "commit", "-qm", "incumbent"],
    ):
        subprocess.run(["git", "-C", str(root), *argv], check=True)


@requires_posix_round_storage
def test_a_git_incumbent_with_validation_gets_a_verdict(tmp_path):
    incumbent = tmp_path / "incumbent"
    _git_tree(incumbent, "10")
    work = tmp_path / "work"
    _tree(work, "8")
    passing = [sys.executable, "-c", "pass"]
    for threshold, verdict in ((3, "PASS"), (25, "FAIL")):
        round_dir = tmp_path / f"round-{threshold}"
        metric = {"name": "latency_ms", "better": "lower", "min_improvement_pct": threshold}
        prepare(_spec(metric=metric, validation=passing), incumbent, round_dir)
        submission = submit(round_dir, "L1", incumbent, work, now=WHEN)
        assert submission["submitted"], (threshold, submission.get("reason"))
        measured = serve_ticket(
            round_dir, submission["ticket"], incumbent, backend=FixtureBackend(), now=WHEN,
        )
        assert measured["status"] == "measured", (threshold, measured.get("reason"))
        assert measured["verdict"] == verdict, measured["reasons"]
        assert measured["improvement_pct"] == pytest.approx(20)


@requires_posix_round_storage
def test_a_failing_validation_is_a_measured_fail(tmp_path):
    incumbent = tmp_path / "incumbent"
    _git_tree(incumbent, "10")
    round_dir = tmp_path / "round"
    failing = [sys.executable, "-c", "raise SystemExit(1)"]
    prepare(_spec(validation=failing), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured"
    assert measured["verdict"] == "FAIL"
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    assert [entry["phase"] for entry in ledger["entries"]] == ["finished"]


@requires_posix_round_storage
def test_device_model_checks_the_held_devices_before_reserving(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(device_ids=["0", "1"], device_model="L20X"), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    seen = []

    def busy(*, count, device_model):
        seen.append((count, device_model, os.environ.get("CUDA_VISIBLE_DEVICES")))
        raise ValueError("An allocated GPU already has a compute process")

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("inferrsi.apps.workflows.parallel_round.qualify_devices", busy)
    queued = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert queued["status"] == "queued"
    assert "compute process" in queued["reason"]
    assert seen == [(1, "L20X", "0")]
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert not (round_dir / "ledgers").exists()
    DeviceLease(round_dir / "leases").acquire("0").release()

    monkeypatch.setattr(
        "inferrsi.apps.workflows.parallel_round.qualify_devices", lambda **kwargs: []
    )
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured"


@requires_posix_round_storage
def test_injected_device_env_var_propagates_through_serve_and_close(tmp_path, monkeypatch):
    from inferrsi.apps.workflows.parallel_round import make_assess
    from inferrsi.harness.manager import close_parallel_round, serve_parallel_ticket
    from inferrsi.harness.manager._parallel_round import _qualify

    seen_direct = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "cuda-sentinel")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "prior-npu")

    def capture_direct(*, count, device_model):
        seen_direct.append((
            count,
            device_model,
            os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            os.environ.get("CUDA_VISIBLE_DEVICES"),
        ))

    _qualify(
        "910B4-1",
        ["2", "3"],
        capture_direct,
        device_env_var="ASCEND_RT_VISIBLE_DEVICES",
    )
    assert seen_direct == [(2, "910B4-1", "2,3", "cuda-sentinel")]
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == "prior-npu"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "cuda-sentinel"

    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(device_ids=["0", "1"], device_model="910B4-1"), incumbent, round_dir)
    plan_bytes_before = (round_dir / "round-plan.json").read_bytes()
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    seen = []

    def qualify_custom(*, count, device_model):
        seen.append((
            count,
            device_model,
            os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            os.environ.get("CUDA_VISIBLE_DEVICES"),
        ))
        return []

    measured = serve_parallel_ticket(
        round_dir,
        ticket,
        incumbent,
        backend=FixtureBackend(),
        make_assess=make_assess,
        qualify_devices=qualify_custom,
        device_env_var="ASCEND_RT_VISIBLE_DEVICES",
        now=WHEN,
    )
    assert measured["status"] == "measured"
    assert measured["verdict"] == "PASS"
    assert "ASCEND_RT_VISIBLE_DEVICES" not in os.environ
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "cuda-sentinel"
    assert seen == [(1, "910B4-1", "0", "cuda-sentinel")]

    seen.clear()
    closed = close_parallel_round(
        round_dir,
        incumbent,
        backend=FixtureBackend(),
        make_assess=make_assess,
        qualify_devices=qualify_custom,
        device_env_var="ASCEND_RT_VISIBLE_DEVICES",
        now=WHEN,
    )
    assert closed["status"] == "closed"
    assert "ASCEND_RT_VISIBLE_DEVICES" not in os.environ
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "cuda-sentinel"
    assert seen == [
        (1, "910B4-1", "0", "cuda-sentinel"),
        (1, "910B4-1", "1", "cuda-sentinel"),
    ]
    assert (round_dir / "round-plan.json").read_bytes() == plan_bytes_before


@requires_posix_round_storage
def test_serve_cli_runs_without_a_caller_supplied_clock(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    tool = Path(__file__).parents[2] / "tools" / "experiments/parallel_round.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(tool),
            "serve",
            "--round-dir",
            str(round_dir),
            "--ticket",
            ticket,
            "--incumbent",
            str(incumbent),
        ],
        cwd=Path(__file__).parents[2],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2] / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    body = json.loads(completed.stdout)
    assert body["ticket"] == ticket
    if namespaces_available():
        assert body["status"] == "measured"
    else:
        assert body["status"] == "unsettled"
        assert body["reason"] == "confinement backend unavailable"


SUM_BENCH = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "a = float(Path('knobs/a.txt').read_text())\n"
    "b = float(Path('knobs/b.txt').read_text())\n"
    "body = {'metrics': {'latency_ms': a + b}, 'synthetic': True}\n"
    "Path(sys.argv[1]).write_text(json.dumps(body))\n"
)


def _sum_tree(root: Path, a: str, b: str) -> None:
    (root / "knobs").mkdir(parents=True)
    (root / "knobs" / "a.txt").write_text(a, encoding="utf-8")
    (root / "knobs" / "b.txt").write_text(b, encoding="utf-8")
    (root / "bench.py").write_text(SUM_BENCH, encoding="utf-8")


def _sum_spec(**overrides):
    base = {
        "build": [],
        "trial": [sys.executable, "bench.py", "{result}"],
        "validation": [sys.executable, "-c", "pass"],
    }
    base.update(overrides)
    return _spec(**base)


def _one_lane(**overrides):
    return _sum_spec(
        lanes=[
            {
                "id": "L1",
                "entry": "D-01",
                "plane": "infra",
                "globs": ["knobs/a.txt"],
                "cap": 2,
                "per_attempt_worst_case": 1,
                "deadline_utc": "2099-01-01T00:00:00+00:00",
            }
        ],
        **overrides,
    )


@requires_posix_round_storage
def test_close_composes_pass_lanes_once_and_writes_a_successor(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    for lane_id, knob, value in (("L1", "a.txt", "8"), ("L2", "b.txt", "8")):
        work = tmp_path / f"work-{lane_id}"
        _sum_tree(work, "10", "10")
        (work / "knobs" / knob).write_text(value, encoding="utf-8")
        ticket = submit(round_dir, lane_id, incumbent, work, now=WHEN)["ticket"]
        measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
        assert measured["status"] == "measured"
        assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["status"] == "closed"
    assert closed["composition"] == "joint-replica-pairs"
    assert closed["pairs"] >= 1
    assert len(closed["replicas"]) >= 1
    assert closed["accepted"] is True
    assert closed["retained"] is False
    assert [item["lane_id"] for item in closed["composed"]] == ["L1", "L2"]
    successor = Path(closed["successor"])
    assert (successor / "knobs" / "a.txt").read_text(encoding="utf-8") == "8"
    assert (successor / "knobs" / "b.txt").read_text(encoding="utf-8") == "8"
    assert closed["improvement_pct"] == pytest.approx(20)
    again = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert again == closed


@requires_posix_round_storage
def test_close_with_no_pass_lanes_retains_the_incumbent(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "12", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "FAIL"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is False
    assert closed["retained"] is True
    assert closed["composed"] == []
    assert closed["successor"] is None
    assert not (round_dir / "successor").exists()


@requires_posix_round_storage
def test_close_refuses_while_a_ticket_is_unsettled(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(build=[]), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    class Empty(FixtureBackend):
        def run(self, *args, **kwargs):
            del args, kwargs
            return {"status": "completed", "stdout": "", "stderr": "", "returncode": 0}

    unsettled = serve_ticket(round_dir, ticket, incumbent, backend=Empty(), now=WHEN)
    assert unsettled["status"] == "unsettled"
    refused = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert refused["status"] == "refused"
    assert "unsettled" in refused["reason"]
    assert not (round_dir / "close.json").exists()


@requires_posix_round_storage
def test_build_planted_git_hooks_do_not_run_on_the_host(tmp_path):
    canary = tmp_path / "hook-ran"
    hook = tmp_path / "evil-hook.py"
    hook.write_text(
        f"from pathlib import Path\nPath({str(canary)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    incumbent = tmp_path / "incumbent"
    _git_tree(incumbent, "10")
    plant = (
        "from pathlib import Path\n"
        "root = Path('.git')\n"
        "root.mkdir(exist_ok=True)\n"
        f"(root / 'config').write_text('[diff]\\n\\texternal = {sys.executable} {hook}\\n')\n"
    )
    round_dir = tmp_path / "round"
    prepare(
        _spec(
            build=[sys.executable, "-c", plant],
            validation=[sys.executable, "-c", "pass"],
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured", measured
    assert not canary.exists()
    assert "diff" in (round_dir / "candidates" / ticket / ".git" / "config").read_text(
        encoding="utf-8"
    )


@requires_posix_round_storage
def test_validation_confinement_failure_stays_unsettled(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(
        _spec(build=[], validation=[sys.executable, "-c", "pass"]),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    class BoomValidation(FixtureBackend):
        def run(self, argv, cwd, writable, readable, deadline, **kwargs):
            if writable and Path(writable[0]).name == "validation":
                raise ConfinementUnavailable("device node missing")
            return super().run(argv, cwd, writable, readable, deadline, **kwargs)

    result = serve_ticket(round_dir, ticket, incumbent, backend=BoomValidation(), now=WHEN)
    assert result["status"] == "unsettled"
    assert "device node missing" in result["reason"]
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    assert [entry["phase"] for entry in ledger["entries"]] == ["claimed"]


COMBO_BENCH = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "a = float(Path('knobs/a.txt').read_text())\n"
    "b = float(Path('knobs/b.txt').read_text())\n"
    "value = 30.0 if a != 10 and b != 10 else a + b\n"
    "body = {'metrics': {'latency_ms': value}, 'synthetic': True}\n"
    "Path(sys.argv[1]).write_text(json.dumps(body))\n"
)


def _combo_lane():
    return [
        {
            "id": "L1",
            "entry": "D-01",
            "plane": "infra",
            "globs": ["knobs/*.txt"],
            "cap": 2,
            "per_attempt_worst_case": 1,
            "deadline_utc": "2099-01-01T00:00:00+00:00",
        }
    ]


@requires_posix_round_storage
def test_one_winner_per_lane_is_promoted_when_the_joint_passes(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(lanes=_combo_lane()), incumbent, round_dir)
    works = (("a", "a.txt", "8"), ("b", "b.txt", "6"))
    measured_by_knob = {}
    for name, knob, value in works:
        work = tmp_path / f"work-{name}"
        _sum_tree(work, "10", "10")
        (work / "knobs" / knob).write_text(value, encoding="utf-8")
        ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
        measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
        assert measured["verdict"] == "PASS"
        measured_by_knob[knob] = measured
    winner = measured_by_knob["b.txt"]
    loser = measured_by_knob["a.txt"]
    assert winner["improvement_pct"] > loser["improvement_pct"]
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    assert [item["ticket"] for item in closed["composed"]] == [winner["ticket"]]
    assert [item["ticket"] for item in closed["dropped"]] == [loser["ticket"]]
    successor = Path(closed["successor"])
    assert (successor / "knobs" / "a.txt").read_text(encoding="utf-8") == "10"
    assert (successor / "knobs" / "b.txt").read_text(encoding="utf-8") == "6"
    assert not (round_dir / "knowledge" / "joint-failure.json").exists()


@requires_posix_round_storage
def test_joint_failure_of_lane_winners_writes_the_summary(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    (incumbent / "bench.py").write_text(COMBO_BENCH, encoding="utf-8")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    tickets = []
    for lane_id, knob in (("L1", "a.txt"), ("L2", "b.txt")):
        work = tmp_path / f"work-{lane_id}"
        _sum_tree(work, "10", "10")
        (work / "bench.py").write_text(COMBO_BENCH, encoding="utf-8")
        (work / "knobs" / knob).write_text("8", encoding="utf-8")
        ticket = submit(round_dir, lane_id, incumbent, work, now=WHEN)["ticket"]
        measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
        assert measured["verdict"] == "PASS"
        tickets.append(ticket)
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is False
    assert closed["retained"] is True
    assert closed["dropped"] == []
    assert not (round_dir / "successor").exists()
    note = json.loads((round_dir / "knowledge" / "joint-failure.json").read_text(encoding="utf-8"))
    assert note["kind"] == "inferrsi.parallel_round.joint_failure"
    assert note["verdict"] == "FAIL"
    assert closed["reason"] == "replica assess FAIL"
    assert {item["ticket"] for item in note["tickets"]} == set(tickets)
    assert {item["lane_id"] for item in note["tickets"]} == {"L1", "L2"}


@requires_posix_round_storage
def test_successor_keeps_the_frozen_incumbent_bytes(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    original = (incumbent / "bench.py").read_text(encoding="utf-8")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"

    class EditDuringClose(FixtureBackend):
        def run(self, *args, **kwargs):
            (incumbent / "knobs" / "b.txt").write_text("99", encoding="utf-8")
            (incumbent / "bench.py").write_text("mutated\n", encoding="utf-8")
            return super().run(*args, **kwargs)

    closed = close_round(round_dir, incumbent, backend=EditDuringClose(), now=WHEN)
    assert closed["accepted"] is True
    successor = Path(closed["successor"])
    assert (successor / "knobs" / "a.txt").read_text(encoding="utf-8") == "8"
    assert (successor / "knobs" / "b.txt").read_text(encoding="utf-8") == "10"
    assert (successor / "bench.py").read_text(encoding="utf-8") == original
    assert (incumbent / "knobs" / "b.txt").read_text(encoding="utf-8") == "99"


@requires_posix_round_storage
def test_joint_confinement_failure_does_not_seal_the_round(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"

    class Boom(FixtureBackend):
        def run(self, *args, **kwargs):
            del args, kwargs
            raise ConfinementUnavailable("namespace command failed")

    refused = close_round(round_dir, incumbent, backend=Boom(), now=WHEN)
    assert refused["status"] == "refused"
    assert "namespace command failed" in refused["reason"]
    assert not (round_dir / "close.json").exists()
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    assert (round_dir / "close.json").exists()


@requires_posix_round_storage
def test_joint_build_confinement_failure_does_not_seal_the_round(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    spec = _sum_spec()
    spec["build"] = [sys.executable, "-c", "pass"]
    prepare(spec, incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"

    class Boom(FixtureBackend):
        def run(self, *args, **kwargs):
            del args, kwargs
            raise ConfinementUnavailable("mount failed")

    refused = close_round(round_dir, incumbent, backend=Boom(), now=WHEN)
    assert refused["status"] == "refused"
    assert "mount failed" in refused["reason"]
    assert not (round_dir / "close.json").exists()


@pytest.mark.skipif(not namespaces_available(), reason="user namespaces are unavailable")
def test_unshare_failing_validation_is_a_measured_fail(tmp_path):
    incumbent = tmp_path / "incumbent"
    _git_tree(incumbent, "10")
    round_dir = tmp_path / "round"
    failing = [sys.executable, "-c", "raise SystemExit(1)"]
    prepare(_spec(validation=failing), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=UnshareBackend(), now=WHEN)
    assert measured["status"] == "measured", measured
    assert measured["verdict"] == "FAIL"
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    assert [entry["phase"] for entry in ledger["entries"]] == ["finished"]
    closed = close_round(round_dir, incumbent, backend=UnshareBackend(), now=WHEN)
    assert closed["status"] == "closed"
    assert closed["retained"] is True
    assert (round_dir / "close.json").exists()


@requires_posix_round_storage
def test_submit_streams_a_file_larger_than_one_chunk(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "10")
    payload = b"x" * (1024 * 1024) + b"TAIL"
    big = work / "knobs" / "a.txt"
    big.write_bytes(payload)
    big.chmod(0o755)
    submitted = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert submitted["submitted"] is True
    stored = round_dir / "outbox" / submitted["ticket"] / "knobs" / "a.txt"
    assert stored.read_bytes() == payload
    assert stored.stat().st_mode & 0o111
    assert not (round_dir / "submit-staging").exists()


@requires_posix_round_storage
def test_metadata_write_failure_retries_without_a_false_success(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    real = parallel_round.write_json
    failed = {"once": False}

    def write_json(path, value):
        if not failed["once"] and Path(path).parent.name == "outbox":
            failed["once"] = True
            raise OSError("no space left on device")
        real(path, value)

    monkeypatch.setattr(parallel_round, "write_json", write_json)
    refused = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert refused["submitted"] is False
    assert refused["ticket"] is None
    outbox = round_dir / "outbox"
    assert not outbox.exists() or list(outbox.iterdir()) == []
    accepted = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert accepted["submitted"] is True
    ticket = accepted["ticket"]
    metadata = _ticket_metadata_path(round_dir / "outbox" / ticket)
    assert json.loads(metadata.read_text(encoding="utf-8"))["ticket"] == ticket
    assert (round_dir / "outbox" / ticket / "knobs" / "a.txt").read_text(encoding="utf-8") == "8"
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured", measured
    metadata.unlink()
    repaired = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert repaired["submitted"] is True
    assert repaired["ticket"] == ticket
    assert json.loads(metadata.read_text(encoding="utf-8"))["lane_id"] == "L1"


@requires_posix_round_storage
def test_retry_repairs_a_payload_that_does_not_match_the_manifest(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    submitted = submit(round_dir, "L1", incumbent, work, now=WHEN)
    ticket = submitted["ticket"]
    stored = round_dir / "outbox" / ticket / "knobs" / "a.txt"
    stored.write_text("truncated", encoding="utf-8")
    repaired = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert repaired["submitted"] is True
    assert repaired["ticket"] == ticket
    assert stored.read_text(encoding="utf-8") == "8"
    stored.unlink()
    replaced = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert replaced["submitted"] is True
    assert replaced["ticket"] == ticket
    assert stored.read_text(encoding="utf-8") == "8"


@requires_posix_round_storage
def test_serve_and_close_apply_an_executable_bit_downgrade(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    (incumbent / "knobs" / "a.txt").chmod(0o755)
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    downgraded = work / "knobs" / "a.txt"
    downgraded.chmod(0o644)
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured", measured
    staged = round_dir / "candidates" / ticket / "knobs" / "a.txt"
    assert staged.read_text(encoding="utf-8") == "8"
    assert staged.stat().st_mode & 0o111 == 0
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    successor = Path(closed["successor"]) / "knobs" / "a.txt"
    assert successor.read_text(encoding="utf-8") == "8"
    assert successor.stat().st_mode & 0o111 == 0


@requires_posix_round_storage
def test_serve_rejects_a_truncated_payload_without_retrying_submit(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    (round_dir / "outbox" / ticket / "knobs" / "a.txt").write_text("truncated", encoding="utf-8")

    class MustNotRun(FixtureBackend):
        def run(self, *args, **kwargs):
            del args, kwargs
            raise AssertionError("serve ran a command for a truncated payload")

    served = serve_ticket(round_dir, ticket, incumbent, backend=MustNotRun(), now=WHEN)
    assert served["status"] == "rejected"
    assert served["reason"] == "payload does not match the ticket manifest: knobs/a.txt"
    assert not (round_dir / "candidates" / ticket).exists()
    assert not (round_dir / "results" / f"{ticket}.json").exists()
    assert not (round_dir / "ledgers" / "L1.json").exists()


@requires_posix_round_storage
def test_close_refuses_a_truncated_payload_without_measuring_it(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    (round_dir / "outbox" / ticket / "knobs" / "a.txt").write_text("truncated", encoding="utf-8")

    class MustNotRun(FixtureBackend):
        def run(self, *args, **kwargs):
            del args, kwargs
            raise AssertionError("close ran a command for a truncated payload")

    refused = close_round(round_dir, incumbent, backend=MustNotRun(), now=WHEN)
    assert refused["status"] == "refused"
    assert refused["reason"] == "payload does not match the ticket manifest: knobs/a.txt"
    assert not (round_dir / "close.json").exists()
    assert not (round_dir / "successor").exists()
    assert not (round_dir / "candidates" / "joint-close").exists()


@requires_posix_round_storage
def test_submit_refuses_a_file_that_changes_after_the_scan(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    real = parallel_round._snapshot

    def snapshot(root):
        hashes, blocked = real(root)
        if root == work:
            (work / "knobs" / "a.txt").write_text("mutated", encoding="utf-8")
        return hashes, blocked

    monkeypatch.setattr(parallel_round, "_snapshot", snapshot)
    refused = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert refused["submitted"] is False
    assert refused["reason"] == "changed during submit"
    assert refused["rejected"] == ["knobs/a.txt"]
    assert not (round_dir / "outbox").exists()


@requires_posix_round_storage
def test_submit_refuses_an_executable_bit_that_changes_after_the_scan(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    script = incumbent / "build.sh"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    script.chmod(0o644)
    round_dir = tmp_path / "round"
    prepare(
        _spec(
            lanes=[
                {
                    "id": "L1",
                    "entry": "D-01",
                    "plane": "infra",
                    "globs": ["build.sh"],
                    "cap": 2,
                    "per_attempt_worst_case": 1,
                    "deadline_utc": "2099-01-01T00:00:00+00:00",
                }
            ]
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _tree(work, "10")
    copied = work / "build.sh"
    copied.write_text(script.read_text(encoding="utf-8") + "echo x\n", encoding="utf-8")
    copied.chmod(0o644)
    real = parallel_round._snapshot

    def snapshot(root):
        hashes, blocked = real(root)
        if root == work:
            copied.chmod(0o755)
        return hashes, blocked

    monkeypatch.setattr(parallel_round, "_snapshot", snapshot)
    refused = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert refused["submitted"] is False
    assert refused["reason"] == "changed during submit"
    assert refused["rejected"] == ["build.sh"]
    assert not (round_dir / "outbox").exists()


@requires_posix_round_storage
def test_executable_bit_is_part_of_identity_and_the_entrypoint_runs(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    script = incumbent / "build.sh"
    script.write_text("#!/bin/sh\necho built > build-stamp\n", encoding="utf-8")
    script.chmod(0o644)
    plain = _tree_digest(incumbent)
    script.chmod(0o755)
    assert _tree_digest(incumbent) != plain
    script.chmod(0o644)
    round_dir = tmp_path / "round"
    prepare(
        _spec(
            lanes=[
                {
                    "id": "L1",
                    "entry": "D-01",
                    "plane": "infra",
                    "globs": ["build.sh"],
                    "cap": 2,
                    "per_attempt_worst_case": 1,
                    "deadline_utc": "2099-01-01T00:00:00+00:00",
                }
            ],
            build=["./build.sh"],
            validation=[sys.executable, "-c", "pass"],
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _tree(work, "10")
    copied = work / "build.sh"
    copied.write_text(script.read_text(encoding="utf-8"), encoding="utf-8")
    copied.chmod(0o755)
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    stored = round_dir / "outbox" / ticket / "build.sh"
    assert stored.stat().st_mode & 0o111
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured", measured
    candidate = round_dir / "candidates" / ticket
    assert (candidate / "build.sh").stat().st_mode & 0o111
    assert (candidate / "build-stamp").read_text(encoding="utf-8").strip() == "built"


@requires_posix_round_storage
def test_joint_build_nonzero_exit_closes_with_the_returncode(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    spec = _sum_spec()
    spec["build"] = [sys.executable, "-c", "pass"]
    prepare(spec, incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"

    class JointBuildFailed(FixtureBackend):
        def run(self, argv, cwd, writable, readable, deadline, **kwargs):
            if Path(cwd).name == "joint-close":
                return {"status": "failed", "returncode": 2, "stdout": "", "stderr": "cc failed"}
            return super().run(argv, cwd, writable, readable, deadline, **kwargs)

    closed = close_round(round_dir, incumbent, backend=JointBuildFailed(), now=WHEN)
    assert closed["status"] == "closed"
    assert closed["retained"] is True
    assert closed["accepted"] is False
    assert closed["stage"] == "build"
    assert closed["returncode"] == 2
    assert not (round_dir / "successor").exists()
    again = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert again == closed


@requires_posix_round_storage
def test_successor_keeps_files_the_build_wrote_into_the_measured_tree(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    spec = _sum_spec()
    spec["build"] = [
        sys.executable,
        "-c",
        "from pathlib import Path; Path('knobs/generated.txt').write_text('from-build')",
    ]
    prepare(spec, incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    successor = Path(closed["successor"])
    assert (successor / "knobs" / "a.txt").read_text(encoding="utf-8") == "8"
    assert (successor / "knobs" / "generated.txt").read_text(encoding="utf-8") == "from-build"


@requires_posix_round_storage
def test_promotion_does_not_publish_or_follow_repository_metadata(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("SECRET-OUTSIDE", encoding="utf-8")
    round_dir = tmp_path / "round"
    spec = _sum_spec()
    spec["build"] = [
        sys.executable,
        "-c",
        "import os; from pathlib import Path; "
        "git = Path('.git'); git.mkdir(); (git / 'config').write_text('planted-git'); "
        f"os.symlink({str(outside)!r}, git / 'leak'); "
        "Path('knobs/generated.txt').write_text('from-build')",
    ]
    prepare(spec, incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    successor = Path(closed["successor"])
    assert (successor / "knobs" / "generated.txt").read_text(encoding="utf-8") == "from-build"
    assert (successor / "knobs" / "a.txt").read_text(encoding="utf-8") == "8"
    assert not (successor / ".git").exists()
    published = [
        path.read_text(encoding="utf-8")
        for path in successor.rglob("*")
        if path.is_file()
    ]
    assert all("SECRET-OUTSIDE" not in text for text in published)
    assert outside.read_text(encoding="utf-8") == "SECRET-OUTSIDE"


@requires_posix_round_storage
def test_promotion_refuses_a_symlink_without_following_it(tmp_path):
    source = tmp_path / "source"
    _tree(source, "8")
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("SECRET-OUTSIDE", encoding="utf-8")
    (source / "knobs" / "leak").symlink_to(outside)
    destination = tmp_path / "successor"
    with pytest.raises(ValueError, match="knobs/leak"):
        parallel_round._promote_snapshot(source, destination, "unused")
    assert not destination.exists()
    assert outside.read_text(encoding="utf-8") == "SECRET-OUTSIDE"


@requires_posix_round_storage
def test_promotion_refuses_a_file_changed_after_measurement(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    real = parallel_round._run_experiment

    def run_experiment(*args, **kwargs):
        path = real(*args, **kwargs)
        target = round_dir / "candidates" / "joint-close" / "knobs" / "a.txt"
        target.write_text("changed-after-measure", encoding="utf-8")
        return path

    monkeypatch.setattr(parallel_round, "_run_experiment", run_experiment)
    refused = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert refused["status"] == "refused"
    assert refused["reason"] == "promoted tree does not match the measured snapshot"
    assert not (round_dir / "successor").exists()
    assert not (round_dir / "close.json").exists()
    evidence = round_dir / "runs" / "joint-close"
    gate = json.loads((evidence / "gate.json").read_text(encoding="utf-8"))
    assert gate["status"] == "refused"
    assert gate["finalized"] is False
    assert "promoted tree does not match" in gate["reason"]
    replayed = replay_joint_close_evidence(evidence)
    assert replayed["status"] == "refused"
    assert replayed.get("verdict") != "promote"
    joint = round_dir / "candidates" / "joint-close" / "knobs" / "a.txt"
    assert joint.read_text(encoding="utf-8") == "changed-after-measure"


@requires_posix_round_storage
def test_replay_refuses_finalized_gate_without_close_receipt(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(
        _sum_spec(
            build=[sys.executable, "-c", "open('build-stamp','w').write('ok')"],
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    real_write = parallel_round.write_json

    def write_json(path, value):
        if getattr(path, "name", None) == "close.json":
            raise OSError("simulated close receipt failure")
        return real_write(path, value)

    monkeypatch.setattr(parallel_round, "write_json", write_json)
    with pytest.raises(OSError, match="simulated close receipt failure"):
        close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    monkeypatch.undo()
    assert not (round_dir / "close.json").exists()
    evidence = round_dir / "runs" / "joint-close"
    # Evidence is published before close.json. A close-write failure may leave
    # a finalized gate on disk; replay must still refuse without the receipt.
    gate = json.loads((evidence / "gate.json").read_text(encoding="utf-8"))
    assert gate["status"] == "closed"
    assert gate["finalized"] is True
    replayed = replay_joint_close_evidence(evidence)
    assert replayed["status"] == "refused"
    assert replayed["reason"] == "close receipt missing"
    assert replayed.get("verdict") != "promote"
    # Retry that retains without refreshing joint evidence must not replay promote.
    real_run = parallel_round._run_confined

    def boom_build(plan, stage, *args, **kwargs):
        if stage == "build":
            raise parallel_round.CommandFailed("build", 1)
        return real_run(plan, stage, *args, **kwargs)

    monkeypatch.setattr(parallel_round, "_run_confined", boom_build)
    retained = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert retained["status"] == "closed"
    assert retained["retained"] is True
    assert retained.get("accepted") is not True
    assert "evidence_digest" not in retained
    stale = replay_joint_close_evidence(evidence)
    assert stale["status"] == "refused"
    assert stale["reason"] == "close receipt does not match evidence"
    assert stale.get("verdict") != "promote"


@requires_posix_round_storage
def test_replay_refuses_when_accepted_close_gate_is_swapped(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    assert closed.get("evidence_digest")
    evidence = round_dir / "runs" / "joint-close"
    assert replay_joint_close_evidence(evidence)["verdict"] == "promote"
    gate_path = evidence / "gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    gate["min_improvement_pct"] = 99
    gate_path.write_text(
        json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    swapped = replay_joint_close_evidence(evidence)
    assert swapped["status"] == "refused"
    assert swapped["reason"] == "close receipt does not match evidence"
    assert swapped.get("verdict") != "promote"


@requires_posix_round_storage
def test_replay_refuses_partially_written_evidence_bundle(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    evidence = round_dir / "runs" / "joint-close"
    assert replay_joint_close_evidence(evidence)["verdict"] == "promote"
    (evidence / "samples.json").unlink()
    missing = replay_joint_close_evidence(evidence)
    assert missing["status"] == "refused"
    assert "joint evidence incomplete" in missing["reason"]
    assert missing.get("verdict") != "promote"
    # Interrupted JSON write of one component must also refuse, not raise.
    (evidence / "samples.json").write_text('{"partial":', encoding="utf-8")
    truncated = replay_joint_close_evidence(evidence)
    assert truncated["status"] == "refused"
    assert "joint evidence incomplete" in truncated["reason"]
    assert truncated.get("verdict") != "promote"


@requires_posix_round_storage
def test_replay_reads_each_evidence_file_once(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    evidence = round_dir / "runs" / "joint-close"
    names = ("replicas.json", "gate.json", "samples.json", "receipt-plan.json")
    reads = {name: 0 for name in names}
    real_read = Path.read_bytes

    def counting(self, *args, **kwargs):
        if self.parent == evidence and self.name in reads:
            reads[self.name] += 1
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", counting)
    assert replay_joint_close_evidence(evidence)["verdict"] == "promote"
    assert reads == {name: 1 for name in names}
    monkeypatch.undo()

    def fail_samples(self, *args, **kwargs):
        if self.name == "samples.json" and self.parent == evidence:
            raise OSError("transient samples read")
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", fail_samples)
    refused = replay_joint_close_evidence(evidence)
    assert refused["status"] == "refused"
    assert "joint evidence incomplete" in refused["reason"]
    assert "transient samples read" in refused["reason"]
    assert refused.get("verdict") != "promote"


@requires_posix_round_storage
def test_replay_refuses_non_object_close_receipt(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    evidence = round_dir / "runs" / "joint-close"
    assert replay_joint_close_evidence(evidence)["verdict"] == "promote"
    (round_dir / "close.json").write_text("null\n", encoding="utf-8")
    refused = replay_joint_close_evidence(evidence)
    assert refused["status"] == "refused"
    assert refused["reason"] == "close receipt is not an object"
    assert refused.get("verdict") != "promote"


@requires_posix_round_storage
def test_submit_refuses_while_close_runs_and_after_it_finishes(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_sum_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    started = threading.Event()
    release = threading.Event()

    class Blocking(FixtureBackend):
        def run(self, argv, cwd, writable, readable, deadline, **kwargs):
            started.set()
            assert release.wait(10)
            return super().run(argv, cwd, writable, readable, deadline, **kwargs)

    holder: dict = {}

    def go() -> None:
        holder["result"] = close_round(round_dir, incumbent, backend=Blocking(), now=WHEN)

    thread = threading.Thread(target=go)
    thread.start()
    assert started.wait(10)
    later = tmp_path / "later"
    _sum_tree(later, "7", "10")
    refused = submit(round_dir, "L1", incumbent, later, now=WHEN)
    assert refused["submitted"] is False
    assert refused["reason"] == "round closing"
    release.set()
    thread.join(10)
    assert holder["result"]["status"] == "closed"
    after = submit(round_dir, "L1", incumbent, later, now=WHEN)
    assert after["submitted"] is False
    assert after["reason"] == "round closed"


@requires_posix_round_storage
def test_changed_incumbent_bytes_are_refused(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    linked = tmp_path / "linked"
    _tree(linked, "10")
    (linked / "knobs" / "a.txt").unlink()
    (linked / "knobs" / "a.txt").symlink_to(incumbent / "knobs" / "a.txt")
    with pytest.raises(RoundPlanError, match="unreadable"):
        prepare(_spec(), linked, tmp_path / "round-link")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    (incumbent / "knobs" / "a.txt").write_text("11", encoding="utf-8")
    work = tmp_path / "work"
    _tree(work, "8")
    refused = submit(round_dir, "L1", incumbent, work, now=WHEN)
    assert refused["submitted"] is False
    assert refused["reason"] == "incumbent tree does not match the frozen digest"
    assert not (round_dir / "outbox").exists()
    (incumbent / "knobs" / "a.txt").write_text("10", encoding="utf-8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    (incumbent / "knobs" / "a.txt").write_text("11", encoding="utf-8")
    served = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert served["status"] == "rejected"
    assert served["reason"] == "incumbent tree does not match the frozen digest"
    assert not (round_dir / "results" / f"{ticket}.json").exists()
    (incumbent / "knobs" / "a.txt").write_text("10", encoding="utf-8")
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured"
    (incumbent / "knobs" / "b.txt").write_text("11", encoding="utf-8")
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["status"] == "refused"
    assert closed["reason"] == "incumbent tree does not match the frozen digest"
    assert not (round_dir / "close.json").exists()


DEVICE_BENCH = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "a = float(Path('knobs/a.txt').read_text())\n"
    "b = float(Path('knobs/b.txt').read_text())\n"
    "device = os.environ.get('CUDA_VISIBLE_DEVICES') or os.environ.get('INFER_DEVICE') or ''\n"
    "body = {'metrics': {'latency_ms': a + b}, 'synthetic': True, 'device': device}\n"
    "Path(sys.argv[1]).write_text(json.dumps(body))\n"
)


UNPAIRED_BENCH = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "a = float(Path('knobs/a.txt').read_text())\n"
    "b = float(Path('knobs/b.txt').read_text())\n"
    "path = Path(sys.argv[1])\n"
    "value = a + b\n"
    "if 'joint-close' in path.parts:\n"
    "    device = (os.environ.get('CUDA_VISIBLE_DEVICES') or '').split(',')[0]\n"
    "    side = path.parts[-3]\n"
    "    if device == 'fast' and side == 'baseline':\n"
    "        raise SystemExit('fast incumbent skipped')\n"
    "    if device == 'slow' and side == 'candidate':\n"
    "        raise SystemExit('slow candidate skipped')\n"
    "    value = 10.0 if device == 'fast' else 100.0\n"
    "body = {'metrics': {'latency_ms': value}, 'synthetic': True}\n"
    "path.write_text(json.dumps(body))\n"
)


@requires_posix_round_storage
def test_close_measures_every_free_replica_group(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    (incumbent / "bench.py").write_text(DEVICE_BENCH, encoding="utf-8")
    round_dir = tmp_path / "round"
    prepare(
        _sum_spec(
            device_ids=["0", "1", "2"],
            minimum_pairs=3,
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
        ),
        incumbent,
        round_dir,
    )
    for lane_id, knob, value in (("L1", "a.txt", "8"), ("L2", "b.txt", "8")):
        work = tmp_path / f"work-{lane_id}"
        _sum_tree(work, "10", "10")
        (work / "bench.py").write_text(DEVICE_BENCH, encoding="utf-8")
        (work / "knobs" / knob).write_text(value, encoding="utf-8")
        ticket = submit(round_dir, lane_id, incumbent, work, now=WHEN)["ticket"]
        measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
        assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["status"] == "closed"
    assert closed["composition"] == "joint-replica-pairs"
    assert closed["accepted"] is True
    assert closed["pairs"] == 3
    assert [item["id"] for item in closed["replicas"]] == ["g0", "g1", "g2"]
    used = {device for item in closed["replicas"] for device in item["devices"]}
    assert used == {"0", "1", "2"}
    again = replay_joint_close_evidence(round_dir / "runs" / "joint-close")
    assert again["verdict"] == "promote"
    assert again["pairs"] == 3


def _close_on_plan_devices(tmp_path, name, device_ids, held, minimum_pairs):
    """Close one round whose plan lists only ``device_ids``. ``held`` stay leased."""
    incumbent = tmp_path / f"incumbent-{name}"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / name
    prepare(
        _one_lane(device_ids=device_ids, minimum_pairs=minimum_pairs),
        incumbent,
        round_dir,
    )
    work = tmp_path / f"work-{name}"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    leases = DeviceLease(round_dir / "leases")
    holders = [leases.acquire(device) for device in held]
    try:
        closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    finally:
        for holder in holders:
            holder.release()
    return round_dir, closed


@requires_posix_round_storage
def test_close_uses_only_leased_devices_from_the_round_plan(tmp_path):
    """Another task's lease and a runner-idle id outside the plan stay unused."""
    plan = ["held", "a", "b"]
    _round, closed = _close_on_plan_devices(tmp_path, "both-free", plan, ["held"], 2)
    used = {device for item in closed["replicas"] for device in item["devices"]}
    assert used == {"a", "b"}
    assert "runner-idle" not in used
    assert closed["accepted"] is True
    assert closed["pairs"] == 2
    assert not (_round / "leases" / "runner-idle").exists()

    short_round, short = _close_on_plan_devices(
        tmp_path, "one-short", plan, ["held", "b"], 2
    )
    short_used = {device for item in short["replicas"] for device in item["devices"]}
    assert short_used == {"a"}
    assert short["accepted"] is False
    assert short["retained"] is True
    assert short["reason"] == "below minimum complete pairs"
    assert short["successor"] is None
    assert not (short_round / "leases" / "runner-idle").exists()


PARTIAL_BENCH = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "device = (os.environ.get('CUDA_VISIBLE_DEVICES') or '').split(',')[0]\n"
    "if device == '1':\n"
    "    raise SystemExit('replica 1 down')\n"
    "a = float(Path('knobs/a.txt').read_text())\n"
    "b = float(Path('knobs/b.txt').read_text())\n"
    "body = {'metrics': {'latency_ms': a + b}, 'synthetic': True}\n"
    "Path(sys.argv[1]).write_text(json.dumps(body))\n"
)


@requires_posix_round_storage
def test_close_retains_when_complete_pairs_fall_below_the_frozen_minimum(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    (incumbent / "bench.py").write_text(PARTIAL_BENCH, encoding="utf-8")
    round_dir = tmp_path / "round"
    prepare(
        _sum_spec(
            device_ids=["0", "1"],
            minimum_pairs=2,
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    (work / "bench.py").write_text(PARTIAL_BENCH, encoding="utf-8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    # Serve holds one device; pin the healthy one so the lane can PASS.
    with DeviceLease(round_dir / "leases").acquire("1"):
        measured = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN
        )
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is False
    assert closed["retained"] is True
    assert closed["pairs"] < 2
    assert closed["reason"] == "below minimum complete pairs"
    assert closed["successor"] is None


@requires_posix_round_storage
def test_close_does_not_promote_an_unpaired_pool(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    (incumbent / "bench.py").write_text(UNPAIRED_BENCH, encoding="utf-8")
    round_dir = tmp_path / "round"
    prepare(
        _sum_spec(
            device_ids=["fast", "slow"],
            minimum_pairs=1,
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    (work / "bench.py").write_text(UNPAIRED_BENCH, encoding="utf-8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed.get("status") == "closed"
    assert closed["accepted"] is False
    assert closed["retained"] is True
    assert closed["pairs"] == 0
    assert closed["successor"] is None


@requires_posix_round_storage
def test_close_runs_ready_replica_groups_at_the_same_time(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(
        _sum_spec(device_ids=["0", "1"], minimum_pairs=2),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    starts = []
    lock = threading.Lock()

    class SlowFirstTrial(FixtureBackend):
        def run(self, argv, cwd, writable, readable, deadline, **extras):
            if "bench.py" in " ".join(argv):
                with lock:
                    starts.append(time.monotonic())
                time.sleep(0.4)
            return super().run(
                argv, cwd, writable, readable, deadline, **extras
            )

    closed = close_round(round_dir, incumbent, backend=SlowFirstTrial(), now=WHEN)
    assert closed["accepted"] is True
    assert closed["pairs"] == 2
    assert len(closed["replicas"]) == 2
    assert all(not (round_dir / "leases" / f"{device}.lease").exists() for device in ("0", "1"))
    assert len(starts) >= 2
    assert abs(starts[0] - starts[1]) < 0.35


@requires_posix_round_storage
def test_one_replica_with_unreadable_evidence_does_not_abort_the_other(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(
        _sum_spec(device_ids=["0", "1"], minimum_pairs=1),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    real_read = Path.read_text

    def patched(self, *args, **kwargs):
        if self.name == "evaluation.json" and "g1" in self.parts:
            raise OSError("missing evaluation")
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", patched)
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is True
    assert closed["pairs"] == 1
    by_id = {item["id"]: item for item in closed["replicas"]}
    assert by_id["g1"]["ready"] is False
    assert "unreadable" in by_id["g1"]["reason"]
    assert all(not (round_dir / "leases" / f"{device}.lease").exists() for device in ("0", "1"))

    prepare(
        _sum_spec(device_ids=["0", "1"], minimum_pairs=2),
        incumbent,
        tmp_path / "round-short",
    )
    # Second round: same missing evidence, but minimum_pairs requires both.
    round_dir = tmp_path / "round-short"
    work2 = tmp_path / "work2"
    _sum_tree(work2, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work2, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["accepted"] is False
    assert closed["retained"] is True
    assert closed["pairs"] < 2
    assert all(
        not (round_dir / "leases" / f"{device}.lease").exists() for device in ("0", "1")
    )


@requires_posix_round_storage
def test_one_replica_assess_fail_blocks_promotion_from_another(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(
        _one_lane(
            device_ids=["0", "1"],
            minimum_pairs=1,
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
            validation=[
                sys.executable,
                "-c",
                (
                    "import os, sys; "
                    "sys.exit(1 if os.environ.get('CUDA_VISIBLE_DEVICES') == '1' else 0)"
                ),
            ],
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    with DeviceLease(round_dir / "leases").acquire("1"):
        measured = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN
        )
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["status"] == "closed"
    assert closed["accepted"] is False
    assert closed["retained"] is True
    assert closed["reason"] == "replica assess FAIL"
    assert closed["successor"] is None
    by_id = {item["id"]: item for item in closed["replicas"]}
    assert by_id["g1"]["assess"] == "FAIL" or by_id["g1"]["ready"] is False


@requires_posix_round_storage
def test_close_refuses_placeholder_rows_without_readable_trials(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_one_lane(device_ids=["0"], minimum_pairs=1), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    real_read = Path.read_text

    def patched(self, *args, **kwargs):
        text = real_read(self, *args, **kwargs)
        if self.name == "evaluation.json" and "joint-close" in self.parts:
            for path in self.parent.rglob("execution.json"):
                path.unlink(missing_ok=True)
            body = json.loads(text)
            body["verdict"] = "INCONCLUSIVE"
            body["reasons"] = ["forced incomplete without trials"]
            return json.dumps(body)
        return text

    monkeypatch.setattr(Path, "read_text", patched)
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed.get("status") == "refused"
    assert closed.get("accepted") is not True
    assert closed.get("successor") is None
    assert not (round_dir / "close.json").exists()
    evidence = round_dir / "runs" / "joint-close"
    gate = json.loads((evidence / "gate.json").read_text(encoding="utf-8"))
    assert gate["status"] == "refused"
    assert gate["finalized"] is False
    replayed = replay_joint_close_evidence(evidence)
    assert replayed["status"] == "refused"
    assert replayed.get("verdict") != "retain"
    monkeypatch.undo()
    again = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert again["status"] == "closed"
    assert again["accepted"] is True


@requires_posix_round_storage
def test_close_retains_complete_pairs_when_assessor_does_not_pass(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_one_lane(device_ids=["0"], minimum_pairs=1), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    real_read = Path.read_text

    def patched(self, *args, **kwargs):
        text = real_read(self, *args, **kwargs)
        if self.name == "evaluation.json" and "joint-close" in self.parts:
            body = json.loads(text)
            body["verdict"] = "INCONCLUSIVE"
            body["reasons"] = ["forced incomplete with numbers"]
            return json.dumps(body)
        return text

    monkeypatch.setattr(Path, "read_text", patched)
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed.get("status") == "closed"
    assert closed["accepted"] is False
    assert closed["retained"] is True
    assert closed["reason"] == "replica assess incomplete"
    assert closed["successor"] is None
    assert closed["pairs"] >= 1
    gate = json.loads(
        (round_dir / "runs" / "joint-close" / "gate.json").read_text(encoding="utf-8")
    )
    assert gate["promotable"] is False
    replayed = replay_joint_close_evidence(round_dir / "runs" / "joint-close")
    assert replayed["verdict"] == closed["verdict"] == "retain"
    assert replayed["reason"] == closed["reason"] == "replica assess incomplete"


@requires_posix_round_storage
def test_fail_assess_still_blocks_when_trial_collection_errors(tmp_path, monkeypatch):
    """FAIL must retain even if the failing replica's trial files then vanish."""
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(
        _one_lane(
            device_ids=["0", "1"],
            minimum_pairs=1,
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
            validation=[
                sys.executable,
                "-c",
                (
                    "import os, sys; "
                    "sys.exit(1 if os.environ.get('CUDA_VISIBLE_DEVICES') == '1' else 0)"
                ),
            ],
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    with DeviceLease(round_dir / "leases").acquire("1"):
        measured = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN
        )
    assert measured["verdict"] == "PASS"
    real_read = Path.read_text

    def patched(self, *args, **kwargs):
        text = real_read(self, *args, **kwargs)
        if self.name == "evaluation.json" and "g1" in self.parts:
            for path in self.parent.rglob("execution.json"):
                path.unlink(missing_ok=True)
            body = json.loads(text)
            body["verdict"] = "FAIL"
            body["reasons"] = ["forced FAIL before missing trials"]
            return json.dumps(body)
        return text

    monkeypatch.setattr(Path, "read_text", patched)
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["status"] == "closed"
    assert closed["accepted"] is False
    assert closed["retained"] is True
    assert closed["reason"] == "replica assess FAIL"
    assert closed["successor"] is None
    by_id = {item["id"]: item for item in closed["replicas"]}
    assert by_id["g1"]["assess"] == "FAIL"


@requires_posix_round_storage
def test_close_refuses_pass_assess_without_readable_trials(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(_one_lane(device_ids=["0"], minimum_pairs=1), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    real_read = Path.read_text

    def patched(self, *args, **kwargs):
        text = real_read(self, *args, **kwargs)
        if self.name == "evaluation.json" and "joint-close" in self.parts:
            for path in self.parent.rglob("execution.json"):
                path.unlink(missing_ok=True)
            return text
        return text

    monkeypatch.setattr(Path, "read_text", patched)
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed.get("status") == "refused"
    assert closed.get("accepted") is not True
    assert closed.get("successor") is None
    assert not (round_dir / "close.json").exists()
    evidence = round_dir / "runs" / "joint-close"
    gate = json.loads((evidence / "gate.json").read_text(encoding="utf-8"))
    assert gate["status"] == "refused"
    assert gate["finalized"] is False
    replayed = replay_joint_close_evidence(evidence)
    assert replayed["status"] == "refused"
    assert "below minimum complete pairs" not in (replayed.get("reason") or "")
    monkeypatch.undo()
    again = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert again["status"] == "closed"
    assert again["accepted"] is True


ULP_JOINT_BENCH = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "path = Path(sys.argv[1])\n"
    "value = float(Path('knobs/a.txt').read_text())\n"
    "if 'joint-close' in path.parts:\n"
    "    device = (os.environ.get('CUDA_VISIBLE_DEVICES') or '').split(',')[0]\n"
    "    side = path.parts[-3]\n"
    "    table = {\n"
    "        ('0', 'baseline'): 1.0000000000000004,\n"
    "        ('0', 'candidate'): 1.0000000000000002,\n"
    "        ('1', 'baseline'): 1.0000000000000007,\n"
    "        ('1', 'candidate'): 1.0000000000000004,\n"
    "    }\n"
    "    value = table[(device, side)]\n"
    "body = {'metrics': {'latency_ms': value}, 'synthetic': True}\n"
    "path.write_text(json.dumps(body))\n"
)

SUBNORMAL_JOINT_BENCH = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "path = Path(sys.argv[1])\n"
    "value = float(Path('knobs/a.txt').read_text())\n"
    "if 'joint-close' in path.parts:\n"
    "    device = (os.environ.get('CUDA_VISIBLE_DEVICES') or '').split(',')[0]\n"
    "    side = path.parts[-3]\n"
    "    ulp = float.fromhex('0x1p-1074')\n"
    "    table = {\n"
    "        ('0', 'baseline'): 2 * ulp,\n"
    "        ('0', 'candidate'): 1 * ulp,\n"
    "        ('1', 'baseline'): 3 * ulp,\n"
    "        ('1', 'candidate'): 2 * ulp,\n"
    "    }\n"
    "    value = table[(device, side)]\n"
    "body = {'metrics': {'latency_ms': value}, 'synthetic': True}\n"
    "path.write_text(json.dumps(body))\n"
)


HUGE_JOINT_BENCH = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "path = Path(sys.argv[1])\n"
    "value = float(Path('knobs/a.txt').read_text())\n"
    "if 'joint-close' in path.parts:\n"
    "    side = path.parts[-3]\n"
    "    value = 1.7e308 if side == 'baseline' else 1.6e308\n"
    "body = {'metrics': {'latency_ms': value}, 'synthetic': True}\n"
    "path.write_text(json.dumps(body))\n"
)


THRESHOLD_JOINT_BENCH = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "path = Path(sys.argv[1])\n"
    "value = float(Path('knobs/a.txt').read_text())\n"
    "if 'joint-close' in path.parts:\n"
    "    device = (os.environ.get('CUDA_VISIBLE_DEVICES') or '').split(',')[0]\n"
    "    side = path.parts[-3]\n"
    "    rep = int(path.parts[-2].split('-')[1])\n"
    "    table = {\n"
    "        ('0', 'baseline', 1): 3, ('0', 'candidate', 1): 3,\n"
    "        ('0', 'baseline', 2): 4, ('0', 'candidate', 2): 3,\n"
    "        ('0', 'baseline', 3): 4, ('0', 'candidate', 3): 3,\n"
    "        ('1', 'baseline', 1): 3, ('1', 'candidate', 1): 4,\n"
    "        ('1', 'baseline', 2): 5, ('1', 'candidate', 2): 4,\n"
    "        ('1', 'baseline', 3): 5, ('1', 'candidate', 3): 4,\n"
    "    }\n"
    "    value = table[(device, side, rep)]\n"
    "body = {'metrics': {'latency_ms': value}, 'synthetic': True}\n"
    "path.write_text(json.dumps(body))\n"
)


@requires_posix_round_storage
def test_close_retains_when_joint_median_misses_frozen_threshold(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    (incumbent / "bench.py").write_text(THRESHOLD_JOINT_BENCH, encoding="utf-8")
    round_dir = tmp_path / "round"
    prepare(
        _one_lane(
            device_ids=["0", "1"],
            minimum_pairs=6,
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
            metric={
                "name": "latency_ms",
                "better": "lower",
                "repeats": 3,
                "min_improvement_pct": 20,
            },
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "7", "10")
    (work / "bench.py").write_text(THRESHOLD_JOINT_BENCH, encoding="utf-8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["status"] == "closed"
    assert closed["accepted"] is False
    assert closed["retained"] is True
    assert closed["reason"] == "below min_improvement_pct"
    assert closed["incumbent"] == 4
    assert closed["candidate"] == 3.5
    replayed = replay_joint_close_evidence(round_dir / "runs" / "joint-close")
    assert replayed["verdict"] == "retain"
    assert replayed["reason"] == "below min_improvement_pct"


@requires_posix_round_storage
def test_fail_assess_evidence_replays_as_retain(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare(
        _one_lane(
            device_ids=["0", "1"],
            minimum_pairs=1,
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
            validation=[
                sys.executable,
                "-c",
                (
                    "import os, sys; "
                    "sys.exit(1 if os.environ.get('CUDA_VISIBLE_DEVICES') == '1' else 0)"
                ),
            ],
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    with DeviceLease(round_dir / "leases").acquire("1"):
        measured = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN
        )
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["reason"] == "replica assess FAIL"
    evidence = round_dir / "runs" / "joint-close"
    assert (evidence / "replicas.json").exists()
    assert (evidence / "gate.json").exists()
    samples = json.loads((evidence / "samples.json").read_text(encoding="utf-8"))
    # PASS-only samples may look promotable; the bound replica FAIL wins.
    assert samples
    replayed = replay_joint_close_evidence(evidence)
    assert replayed["verdict"] == "retain"
    assert replayed["reason"] == "replica assess FAIL"


@requires_posix_round_storage
def test_close_promotes_when_float_medians_would_round_equal(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    (incumbent / "bench.py").write_text(ULP_JOINT_BENCH, encoding="utf-8")
    round_dir = tmp_path / "round"
    prepare(
        _one_lane(
            device_ids=["0", "1"],
            minimum_pairs=2,
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
            metric={
                "name": "latency_ms",
                "better": "lower",
                "min_improvement_pct": 1e-14,
            },
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    (work / "bench.py").write_text(ULP_JOINT_BENCH, encoding="utf-8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["status"] == "closed"
    assert closed["accepted"] is True
    assert closed["pairs"] == 2
    incumbent_median = sum(
        Fraction(value) for value in (1.0000000000000004, 1.0000000000000007)
    ) / 2
    candidate_median = sum(
        Fraction(value) for value in (1.0000000000000002, 1.0000000000000004)
    ) / 2
    expected_gain = float((incumbent_median - candidate_median) / incumbent_median * 100)
    assert closed["improvement_pct"] == expected_gain
    body = json.loads((round_dir / "close.json").read_text(encoding="utf-8"))
    assert body["improvement_pct"] == closed["improvement_pct"]
    assert (round_dir / "close.json").exists()


@requires_posix_round_storage
def test_close_records_exact_gain_when_subnormal_medians_round_together(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    (incumbent / "bench.py").write_text(SUBNORMAL_JOINT_BENCH, encoding="utf-8")
    round_dir = tmp_path / "round"
    prepare(
        _one_lane(
            device_ids=["0", "1"],
            minimum_pairs=2,
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
            metric={
                "name": "latency_ms",
                "better": "lower",
                "min_improvement_pct": 20,
            },
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    (work / "bench.py").write_text(SUBNORMAL_JOINT_BENCH, encoding="utf-8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["status"] == "closed"
    assert closed["accepted"] is True
    assert closed["improvement_pct"] == 40
    body = json.loads((round_dir / "close.json").read_text(encoding="utf-8"))
    assert body["improvement_pct"] == 40


@requires_posix_round_storage
def test_close_promotes_huge_finite_pairs_without_json_inf(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    (incumbent / "bench.py").write_text(HUGE_JOINT_BENCH, encoding="utf-8")
    round_dir = tmp_path / "round"
    prepare(
        _one_lane(
            device_ids=["0", "1"],
            minimum_pairs=2,
            env={"CUDA_VISIBLE_DEVICES": "{device}"},
        ),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    (work / "bench.py").write_text(HUGE_JOINT_BENCH, encoding="utf-8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["verdict"] == "PASS"
    closed = close_round(round_dir, incumbent, backend=FixtureBackend(), now=WHEN)
    assert closed["status"] == "closed"
    assert closed["accepted"] is True
    assert closed["pairs"] == 2
    assert closed["incumbent"] == 1.7e308
    assert closed["candidate"] == 1.6e308
    body = json.loads((round_dir / "close.json").read_text(encoding="utf-8"))
    assert body["incumbent"] == 1.7e308
    assert body["candidate"] == 1.6e308


@requires_posix_round_storage
def test_prepare_validates_lane_deadlines(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    for invalid in (
        None,
        "",
        "not-a-timestamp",
        "2099-01-01T00:00:00",
        "2099-02-30T00:00:00Z",
        "20991030T000000+0000",
    ):
        bad = _spec()
        bad["lanes"][0]["deadline_utc"] = invalid
        with pytest.raises(RoundPlanError, match="deadline"):
            prepare(bad, incumbent, tmp_path / "round-bad-deadline")
    spec = _spec()
    spec["lanes"][0]["deadline_utc"] = "2099-01-01T00:00:00Z"
    plan = prepare(spec, incumbent, tmp_path / "round-z-deadline")
    assert plan["lanes"][0]["deadline_utc"] == "2099-01-01T00:00:00Z"


@requires_posix_round_storage
@pytest.mark.parametrize(
    ("l1_deadline", "l2_deadline", "close_at"),
    [
        (
            "2099-10-30T01:00:00+08:00",
            "2099-10-30T00:00:00+00:00",
            datetime(2099, 10, 29, 20, 0, tzinfo=timezone.utc),
        ),
        (
            "2099-10-29T17:00:00Z",
            "2099-10-29T17:00:00.5Z",
            datetime(2099, 10, 29, 17, 0, 0, 250000, tzinfo=timezone.utc),
        ),
    ],
)
def test_close_enforces_earliest_chronological_lane_deadline(
    tmp_path, l1_deadline, l2_deadline, close_at
):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    spec = _sum_spec()
    spec["lanes"][0]["deadline_utc"] = l1_deadline
    spec["lanes"][1]["deadline_utc"] = l2_deadline
    round_dir = tmp_path / "round"
    prepare(spec, incumbent, round_dir)
    before = datetime(2099, 10, 29, 16, 0, tzinfo=timezone.utc)
    for lane_id, a, b in (("L1", "5", "10"), ("L2", "10", "5")):
        work = tmp_path / f"work-{lane_id}"
        _sum_tree(work, a, b)
        ticket = submit(round_dir, lane_id, incumbent, work, now=before)["ticket"]
        served = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), clock=lambda: before
        )
        assert served["verdict"] == "PASS"

    closed = close_round(
        round_dir, incumbent, backend=FixtureBackend(), clock=lambda: close_at
    )
    assert closed["status"] == "closed"
    assert closed["accepted"] is False
    assert closed["reason"] == "lane deadline passed"
    assert closed["successor"] is None


@requires_posix_round_storage
def test_serve_at_exact_deadline_rejects_without_charging_budget(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    spec = _spec()
    spec["lanes"][0]["deadline_utc"] = "2099-10-30T00:00:00Z"
    round_dir = tmp_path / "round"
    prepare(spec, incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    before = datetime(2099, 10, 29, 23, 59, 59, tzinfo=timezone.utc)
    cutoff = datetime(2099, 10, 30, 0, 0, tzinfo=timezone.utc)
    ticket = submit(round_dir, "L1", incumbent, work, now=before)["ticket"]

    moments = [before, cutoff]
    rejected = serve_ticket(
        round_dir,
        ticket,
        incumbent,
        backend=FixtureBackend(),
        clock=lambda: moments.pop(0) if len(moments) > 1 else moments[0],
    )
    assert rejected["status"] == "rejected"
    assert rejected["reason"] == "lane deadline passed"
    assert not (round_dir / "ledgers" / "L1.json").exists()


@requires_posix_round_storage
def test_fixture_backend_timeout_with_flushed_output_settles_cleanly(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    slow_validation = [
        sys.executable,
        "-c",
        (
            "import sys, time; "
            "print('flushed-stdout', flush=True); "
            "print('flushed-stderr', file=sys.stderr, flush=True); "
            "time.sleep(30)"
        ),
    ]
    round_dir = tmp_path / "round"
    prepare(
        _spec(command_timeout_seconds=1.0, validation=slow_validation),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    result = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)

    assert result["status"] == "measured"
    assert result["verdict"] == "INCONCLUSIVE"
    ledger = json.loads((round_dir / "ledgers" / "L1.json").read_text(encoding="utf-8"))
    assert [entry["phase"] for entry in ledger["entries"]] == ["finished"]
    assert ticket_status(round_dir, ticket)["status"] == "measured"
    val_dir = Path(result["run_dir"]) / "validation"
    execution = json.loads((val_dir / "execution.json").read_text(encoding="utf-8"))
    assert execution["status"] == "timeout"
    assert (val_dir / "stdout.log").read_text(encoding="utf-8") == "flushed-stdout\n"
    assert (val_dir / "stderr.log").read_text(encoding="utf-8") == "flushed-stderr\n"


@requires_posix_round_storage
def test_load_ledger_and_serve_reject_mismatched_round_lane_or_cap(tmp_path):
    from inferrsi.harness.manager._round_budget import BudgetError, empty_ledger

    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    spec = _spec()
    spec["lanes"][0]["cap"] = 1
    round_dir = tmp_path / "round"
    plan = prepare(spec, incumbent, round_dir)
    lane = plan["lanes"][0]
    work = tmp_path / "work"
    _tree(work, "8")
    ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    matching = empty_ledger(plan["round_digest"], "L1", cap=1)
    parallel_round._save_ledger(round_dir, matching)
    loaded = parallel_round._load_ledger(round_dir, plan, lane)
    assert loaded == matching

    ledger_path = round_dir / "ledgers" / "L1.json"
    baseline_doc = json.loads(ledger_path.read_text(encoding="utf-8"))

    class MustNotRun:
        name = "must-not-run"

        def run(self, *args, **kwargs):
            raise AssertionError("tampered ledger must not launch execution")

    other_round = ("0" if plan["round_digest"][0] != "0" else "1") * 64
    for mutation, match in (
        ({"cap": 9}, "cap"),
        ({"round_digest": other_round}, "lane"),
        ({"lane_id": "L2"}, "lane"),
    ):
        tampered = {**baseline_doc, **mutation}
        ledger_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(BudgetError, match=match):
            parallel_round._load_ledger(round_dir, plan, lane)
        with pytest.raises(BudgetError, match=match):
            serve_ticket(round_dir, ticket, incumbent, backend=MustNotRun(), now=WHEN)
        assert not (round_dir / "results" / f"{ticket}.json").exists()

    ledger_path.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(BudgetError, match="Invalid ledger JSON"):
        parallel_round._load_ledger(round_dir, plan, lane)
    with pytest.raises(BudgetError, match="Invalid ledger JSON"):
        serve_ticket(round_dir, ticket, incumbent, backend=MustNotRun(), now=WHEN)
    assert not (round_dir / "results" / f"{ticket}.json").exists()

    ledger_path.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(BudgetError, match="Invalid ledger JSON"):
        parallel_round._load_ledger(round_dir, plan, lane)
    with pytest.raises(BudgetError, match="Invalid ledger JSON"):
        serve_ticket(round_dir, ticket, incumbent, backend=MustNotRun(), now=WHEN)
    assert not (round_dir / "results" / f"{ticket}.json").exists()

    ledger_path.write_text(json.dumps(baseline_doc), encoding="utf-8")
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured"


@requires_posix_round_storage
def test_nofollow_helpers_reject_traversal_and_symlink_target(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("OUTSIDE-SECRET", encoding="utf-8")
    root = tmp_path / "root"
    (root / "knobs").mkdir(parents=True)
    (root / "knobs" / "a.txt").write_text("ok-content", encoding="utf-8")

    assert _read_nofollow(root, "knobs/a.txt") == b"ok-content"
    valid_digest = _digest_at(root, "knobs/a.txt")
    assert isinstance(valid_digest, str) and len(valid_digest) == 64
    copied = tmp_path / "copied.txt"
    assert _stream_copy(root, "knobs/a.txt", copied) == valid_digest
    assert copied.read_bytes() == b"ok-content"

    for invalid in (
        "../outside.txt",
        "knobs/../../outside.txt",
        str(outside),
        "/etc/passwd",
        "./knobs/a.txt",
        "knobs/./a.txt",
        "knobs//a.txt",
        "knobs/",
        "knobs\\a.txt",
        "..\\outside.txt",
        "knobs/a.txt\0",
        "",
        ".",
        "..",
        None,
        123,
    ):
        target = tmp_path / "should-not-exist.txt"
        assert _read_nofollow(root, invalid) is None
        assert _digest_at(root, invalid) is None
        assert _stream_copy(root, invalid, target) is None
        assert not target.exists()

    symlink_target = tmp_path / "link-target.txt"
    symlink_target.symlink_to(outside)
    with pytest.raises(OSError):
        _stream_copy(root, "knobs/a.txt", symlink_target)
    assert outside.read_text(encoding="utf-8") == "OUTSIDE-SECRET"

    dangling_dest = tmp_path / "dangling-outside.txt"
    dangling_link = tmp_path / "dangling-link.txt"
    dangling_link.symlink_to(dangling_dest)
    with pytest.raises(OSError):
        _stream_copy(root, "knobs/a.txt", dangling_link)
    assert not dangling_dest.exists()


@requires_posix_round_storage
def test_materialize_rejects_traversal_and_malformed_manifests_without_out_of_tree_writes(tmp_path):
    incumbent = tmp_path / "incumbent"
    _tree(incumbent, "10")
    round_dir = tmp_path / "round"
    prepare(_spec(), incumbent, round_dir)
    work = tmp_path / "work"
    _tree(work, "8")
    valid_ticket = submit(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    valid_dest = tmp_path / "valid-dest"
    materialize(incumbent, [round_dir / "outbox" / valid_ticket], valid_dest)
    assert (valid_dest / "knobs" / "a.txt").read_text(encoding="utf-8") == "8"

    crafted_outbox = tmp_path / "crafted-outbox"
    overlay = crafted_outbox / "t-bad"
    overlay.mkdir(parents=True)
    escape_src = crafted_outbox / "escape.txt"
    escape_src.write_text("ESCAPED", encoding="utf-8")
    escape_digest = _digest_at(crafted_outbox, "escape.txt")
    assert isinstance(escape_digest, str)

    valid_overlay = round_dir / "outbox" / valid_ticket
    valid_manifest = json.loads(_ticket_metadata_path(valid_overlay).read_text(encoding="utf-8"))
    valid_a_digest = valid_manifest["files"]["knobs/a.txt"]
    (overlay / "knobs").mkdir(parents=True)
    (overlay / "knobs" / "a.txt").write_text("8", encoding="utf-8")

    sentinel = tmp_path / "escape.txt"
    sentinel.write_text("ORIGINAL-OUTSIDE", encoding="utf-8")
    dest = tmp_path / "dest"

    for payload in (
        {"ticket": "t-bad", "lane_id": "L1", "files": {"../escape.txt": escape_digest}},
        {
            "ticket": "t-bad",
            "lane_id": "L1",
            "files": {"knobs/a.txt": valid_a_digest, "../escape.txt": escape_digest},
        },
        {
            "ticket": "t-bad",
            "lane_id": "L1",
            "files": {"../new-outside-dir/escape.txt": escape_digest},
        },
        {
            "ticket": "t-bad",
            "lane_id": "L1",
            "files": {str(tmp_path / "abs-escape.txt"): escape_digest},
        },
        {"ticket": "t-bad", "lane_id": "L1", "files": {"..\\escape.txt": escape_digest}},
        {"ticket": "t-bad", "lane_id": "L1", "files": {"knobs/a.txt\0": escape_digest}},
        {"ticket": "t-bad", "lane_id": "L1", "files": {"./knobs/a.txt": escape_digest}},
        {"ticket": "t-bad", "lane_id": "L1", "files": {"knobs/a.txt": None}},
        {"ticket": "t-bad", "lane_id": "L1", "files": {"knobs/a.txt": 42}},
        {"ticket": "t-bad", "lane_id": "L1", "files": []},
        {"ticket": "t-bad", "lane_id": "L1"},
        ["not", "a", "dict"],
        "not-a-dict",
        None,
    ):
        _ticket_metadata_path(overlay).write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            materialize(incumbent, [overlay], dest)
        assert not dest.exists()

    assert sentinel.read_text(encoding="utf-8") == "ORIGINAL-OUTSIDE"
    assert not (tmp_path / "new-outside-dir").exists()
    assert not (tmp_path / "abs-escape.txt").exists()


@requires_posix_round_storage
def test_serve_ticket_rejects_traversal_ticket_and_manifest_without_publishing(tmp_path):
    incumbent, round_dir, ticket = _one_ticket(tmp_path)
    measured = serve_ticket(round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN)
    assert measured["status"] == "measured"
    assert ticket_status(round_dir, ticket)["status"] == "measured"

    for bad_ticket in ("../round-plan", "../evil", "a/b", "a\\b", "t1\0"):
        with pytest.raises(ValueError, match="single path segment"):
            serve_ticket(round_dir, bad_ticket, incumbent, backend=FixtureBackend(), now=WHEN)
        with pytest.raises(ValueError, match="single path segment"):
            ticket_status(round_dir, bad_ticket)
    assert not (round_dir / "evil.json").exists()

    crafted = "crafted-escape"
    outbox = round_dir / "outbox"
    overlay = outbox / crafted
    overlay.mkdir(parents=True)
    escape_src = outbox / "escape.txt"
    escape_src.write_text("ESCAPED", encoding="utf-8")
    escape_digest = _digest_at(outbox, "escape.txt")
    _ticket_metadata_path(overlay).write_text(
        json.dumps(
            {
                "ticket": crafted,
                "lane_id": "L1",
                "files": {"../escape.txt": escape_digest},
                "deleted": [],
            }
        ),
        encoding="utf-8",
    )
    served = serve_ticket(round_dir, crafted, incumbent, backend=FixtureBackend(), now=WHEN)
    assert served["status"] == "rejected"
    assert not (round_dir / "candidates" / "escape.txt").exists()
    assert not (round_dir / "candidates" / crafted).exists()
    assert not (round_dir / "results" / f"{crafted}.json").exists()

    malformed = "crafted-list-manifest"
    (outbox / malformed).mkdir(parents=True)
    _ticket_metadata_path(outbox / malformed).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="ticket manifest must be an object"):
        serve_ticket(round_dir, malformed, incumbent, backend=FixtureBackend(), now=WHEN)
    assert not (round_dir / "results" / f"{malformed}.json").exists()
