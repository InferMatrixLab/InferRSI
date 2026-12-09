"""Unit tests for the vLLM-Omni pilot runner harness fixes (no device, no server)."""

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "vllm_omni"))
import run_omni_npu_pilot as pilot  # noqa: E402

PARENT_SOURCE = (
    "def minimax_h3_rf_v_to_x0(xt, sigma_t, v):\n"
    "    x0 = xt + sigma_t * v\n"
    "    return x0\n"
)


def _module_file(tmp_path: Path) -> Path:
    path = tmp_path / "scheduling_minimax_h3_euler_ancestral.py"
    path.write_text(PARENT_SOURCE, encoding="utf-8")
    return path


def _statuses(*values: int):
    calls: list[tuple[str, dict, float]] = []

    def post(base_url: str, fields: dict, *, timeout_s: float):
        calls.append((base_url, fields, timeout_s))
        status = values[min(len(calls) - 1, len(values) - 1)]
        return status, b"", {}, 1.0, 2.0

    return post, calls


# --- Defect 1: cold-candidate must really mount the visible source -------------------


def test_visible_source_guard_accepts_the_visible_variant():
    visible = pilot._make_visible_source(PARENT_SOURCE)
    assert pilot.VISIBLE_PERTURBATION in visible
    pilot._require_visible_source(
        visible, arm_name="cold-candidate", parent_source=PARENT_SOURCE
    )


def test_visible_source_guard_rejects_an_unmounted_parent_source():
    with pytest.raises(RuntimeError, match="was not mounted"):
        pilot._require_visible_source(
            PARENT_SOURCE, arm_name="cold-candidate", parent_source=PARENT_SOURCE
        )


def test_visible_source_guard_rejects_a_parent_identical_source():
    already = PARENT_SOURCE.replace("sigma_t * v", "sigma_t * v * 1.15")
    with pytest.raises(RuntimeError, match="byte-identical"):
        pilot._require_visible_source(
            already, arm_name="cold-candidate", parent_source=already
        )


def test_mount_visible_source_overwrites_the_module_and_records_digests(tmp_path: Path):
    path = _module_file(tmp_path)
    record = pilot._mount_visible_source(path)

    assert record["visible_source_mounted"] is True
    assert record["parent_source"] == PARENT_SOURCE
    assert pilot.VISIBLE_PERTURBATION in path.read_text(encoding="utf-8")
    assert record["mounted_sha256"] != record["parent_sha256"]
    assert Path(record["backup_path"]).read_text(encoding="utf-8") == PARENT_SOURCE


def test_restore_visible_source_puts_the_parent_bytes_back(tmp_path: Path):
    path = _module_file(tmp_path)
    record = pilot._mount_visible_source(path)
    restored = pilot._restore_visible_source(record)

    assert path.read_text(encoding="utf-8") == PARENT_SOURCE
    assert restored["restore_verified"] is True
    assert restored["restored_sha256"] == record["parent_sha256"]
    assert not Path(record["backup_path"]).exists()


def test_restore_visible_source_raises_when_the_digest_does_not_match(tmp_path: Path):
    path = _module_file(tmp_path)
    record = pilot._mount_visible_source(path)
    record["parent_sha256"] = "0" * 64

    with pytest.raises(RuntimeError, match="restore failed"):
        pilot._restore_visible_source(record)
    assert Path(record["backup_path"]).is_file()


def test_visible_source_mount_restores_when_the_arm_raises(tmp_path: Path, monkeypatch):
    path = _module_file(tmp_path)
    monkeypatch.setattr(pilot, "_resolve_module_file", lambda module: path)

    with pytest.raises(RuntimeError, match="launch failed"):
        with pilot._visible_source_mount(True, module="pkg.mod") as record:
            assert pilot.VISIBLE_PERTURBATION in path.read_text(encoding="utf-8")
            raise RuntimeError("launch failed")

    assert path.read_text(encoding="utf-8") == PARENT_SOURCE
    assert record["restore_verified"] is True
    assert record["restored_sha256"] == record["parent_sha256"]
    assert not Path(record["backup_path"]).exists()


def test_visible_source_mount_disabled_leaves_the_module_untouched(tmp_path: Path):
    path = _module_file(tmp_path)
    with pilot._visible_source_mount(False) as record:
        assert record["visible_source_mounted"] is False
    assert path.read_text(encoding="utf-8") == PARENT_SOURCE


def test_resolve_module_file_returns_an_on_disk_source_file():
    path = pilot._resolve_module_file("json")
    assert path.is_file()
    assert path.suffix == ".py"


def test_resolve_module_file_raises_for_an_unknown_module():
    with pytest.raises(RuntimeError, match="has no on-disk source file"):
        pilot._resolve_module_file("inferrsi_no_such_module_for_the_pilot_test")
    with pytest.raises(RuntimeError, match="cannot resolve module"):
        pilot._resolve_module_file("inferrsi_no_such_package_for_the_pilot_test.mod")


def test_cold_arm_mount_flag_defaults_to_off():
    default = inspect.signature(pilot.run_cold_arm).parameters["mount_visible_source"].default
    assert default is False


def test_cli_forwards_the_mount_flag(monkeypatch, tmp_path: Path):
    captured: dict = {}

    def fake_cold_arm(model, out, arm_name, **kwargs):
        captured["arm"] = arm_name
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(pilot, "run_cold_arm", fake_cold_arm)
    argv = ["--arm", "cold-candidate", "--model", "/models/H3", "--output", str(tmp_path)]

    assert pilot.main(argv) == 0
    assert captured["arm"] == "cold-candidate"
    assert captured["mount_visible_source"] is False

    assert pilot.main([*argv, "--mount-visible-source"]) == 0
    assert captured["mount_visible_source"] is True


# --- Defect 2: the drain window must not be vacuous on a fast device -----------------


def test_wait_for_inflight_lease_returns_once_a_lease_is_observed(tmp_path: Path):
    lock = tmp_path / "gate.lock"
    seen: list[Path] = []

    def probe(path: Path) -> bool:
        seen.append(path)
        return len(seen) >= 3

    observed = pilot._wait_for_inflight_lease(
        lock, timeout_s=5.0, poll_s=0.0, probe=probe, request_done=lambda: False
    )
    assert seen == [lock, lock, lock]
    assert isinstance(observed, float)


def test_wait_for_inflight_lease_raises_when_the_request_already_answered(tmp_path: Path):
    with pytest.raises(RuntimeError, match="no lease left to drain"):
        pilot._wait_for_inflight_lease(
            tmp_path / "gate.lock",
            timeout_s=5.0,
            poll_s=0.0,
            probe=lambda path: False,
            request_done=lambda: True,
        )


def test_wait_for_inflight_lease_raises_on_the_deadline(tmp_path: Path):
    with pytest.raises(RuntimeError, match="vacuous drain window"):
        pilot._wait_for_inflight_lease(
            tmp_path / "gate.lock",
            timeout_s=0.05,
            poll_s=0.01,
            probe=lambda path: False,
        )


@pytest.mark.skipif(os.name != "posix", reason="the admission lease is a POSIX flock")
def test_inflight_lease_probe_detects_a_held_shared_flock(tmp_path: Path):
    from fcntl import LOCK_SH, flock

    lock = tmp_path / "gate.lock"
    lock.touch()
    assert pilot._inflight_lease_held(lock) is False
    with lock.open("rb") as holder:
        flock(holder, LOCK_SH)
        assert pilot._inflight_lease_held(lock) is True
    assert pilot._inflight_lease_held(lock) is False


def test_wait_for_gate_closed_returns_once_the_gate_is_closed(tmp_path: Path):
    gate_mode = tmp_path / "gate.mode"
    gate_mode.write_bytes(b"open")
    gate_mode.write_bytes(b"closed")
    assert isinstance(pilot._wait_for_gate_closed(gate_mode, timeout_s=1.0, poll_s=0.0), float)


def test_wait_for_gate_closed_raises_when_the_gate_stays_open(tmp_path: Path):
    gate_mode = tmp_path / "gate.mode"
    gate_mode.write_bytes(b"open")
    with pytest.raises(RuntimeError, match="was not closed"):
        pilot._wait_for_gate_closed(gate_mode, timeout_s=0.05, poll_s=0.01)


def test_probe_drain_window_probes_at_least_once_when_the_install_settled():
    post, calls = _statuses(200)
    records, first_503 = pilot._probe_drain_window(
        post,
        "http://127.0.0.1:8000",
        {"num_inference_steps": 1},
        install_pending=lambda: False,
        pause_s=0.0,
    )
    assert len(calls) == 1
    assert len(records) == 1
    assert records[0]["status"] == 200
    assert first_503 is None


def test_probe_drain_window_stops_at_the_first_503():
    post, calls = _statuses(200, 503, 503)
    records, first_503 = pilot._probe_drain_window(
        post,
        "http://127.0.0.1:8000",
        {"num_inference_steps": 1},
        install_pending=lambda: True,
        pause_s=0.0,
    )
    assert len(calls) == 2
    assert [entry["status"] for entry in records] == [200, 503]
    assert first_503 is records[1]


def test_probe_drain_window_keeps_probing_while_the_install_is_pending():
    post, calls = _statuses(200)
    pending = {"left": 3}

    def install_pending() -> bool:
        pending["left"] -= 1
        return pending["left"] > 0

    records, first_503 = pilot._probe_drain_window(
        post,
        "http://127.0.0.1:8000",
        {"num_inference_steps": 1},
        install_pending=install_pending,
        pause_s=0.0,
    )
    assert len(calls) == 3
    assert len(records) == 3
    assert first_503 is None
