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


def test_mount_visible_source_refuses_a_leftover_backup_from_an_interrupted_run(tmp_path: Path):
    """A retry after an interrupted mount must not overwrite the only parent backup.

    The first run stopped before its restore, so the installed module still
    carries the candidate. Reading that module as the parent would write the
    candidate over the backup and lose the original source for good.
    """
    path = _module_file(tmp_path)
    first = pilot._mount_visible_source(path)
    backup = Path(first["backup_path"])
    original = backup.read_bytes()
    assert pilot.VISIBLE_PERTURBATION in path.read_text(encoding="utf-8")

    with pytest.raises(RuntimeError, match="already exists"):
        pilot._mount_visible_source(path)

    assert backup.read_bytes() == original
    restored = pilot._restore_visible_source(first)
    assert restored["restore_verified"] is True
    assert path.read_bytes() == original


def test_mount_and_restore_preserve_the_parent_bytes_of_a_mixed_newline_module(
    tmp_path: Path,
):
    """A text round trip normalizes line endings, so the parent must travel as bytes.

    Reading with ``read_text`` turns ``\\r\\n`` and a lone ``\\n`` alike into
    ``\\n``, and a text write translates ``\\n`` back to the platform separator,
    so an otherwise clean mount and restore rewrites the installed module.
    """
    path = tmp_path / "scheduling_minimax_h3_euler_ancestral.py"
    parent_bytes = (
        "def minimax_h3_rf_v_to_x0(xt, sigma_t, v):\r\n"
        "    x0 = xt + sigma_t * v\r\n"
        "    return x0\n"
    ).encode("utf-8")
    path.write_bytes(parent_bytes)

    record = pilot._mount_visible_source(path)
    assert path.read_bytes() != parent_bytes
    assert Path(record["backup_path"]).read_bytes() == parent_bytes
    restored = pilot._restore_visible_source(record)

    assert restored["restore_verified"] is True
    assert path.read_bytes() == parent_bytes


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


# --- Defect 4: a mount that fails before it returns must still restore ---------


def _backup_of(path: Path) -> Path:
    return path.with_name(path.name + ".inferrsi-parent-backup")


def test_mount_restores_the_module_when_the_target_write_fails(tmp_path: Path, monkeypatch):
    """The target write runs before the caller's ``finally``, so the mount restores itself.

    A write that dies half way leaves the installed module truncated. Nothing
    downstream reaches the ``finally`` of ``_visible_source_mount``, because the
    mount never returned a record.
    """
    path = _module_file(tmp_path)
    original = path.read_bytes()
    real_write_bytes = Path.write_bytes
    target_writes = {"n": 0}

    def failing_write(self, data):
        if self == path:
            target_writes["n"] += 1
            if target_writes["n"] == 1:
                with self.open("wb") as fh:
                    fh.write(data[:10])
                raise OSError("No space left on device")
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", failing_write)

    with pytest.raises(RuntimeError) as excinfo:
        pilot._mount_visible_source(path)

    assert "was restored to the pre-mount parent" in str(excinfo.value)
    assert "No space left on device" in str(excinfo.value)
    assert target_writes["n"] == 2
    assert path.read_bytes() == original
    assert not _backup_of(path).exists()


def test_mount_restores_the_module_when_the_post_write_digest_check_fails(
    tmp_path: Path, monkeypatch
):
    """The mounted digest must match the source that was written, or the mount undoes itself."""
    path = _module_file(tmp_path)
    original = path.read_bytes()
    real_sha256_file = pilot._sha256_file
    digests = {"n": 0}

    def wrong_digest(p: Path) -> str:
        digests["n"] += 1
        if digests["n"] == 2:  # the parent digest, then the digest of what was written
            return "0" * 64
        return real_sha256_file(p)

    monkeypatch.setattr(pilot, "_sha256_file", wrong_digest)

    with pytest.raises(RuntimeError) as excinfo:
        pilot._mount_visible_source(path)

    assert "is not the digest of the visible source" in str(excinfo.value)
    assert "was restored to the pre-mount parent" in str(excinfo.value)
    assert path.read_bytes() == original
    assert not _backup_of(path).exists()


def test_mount_keeps_the_backup_when_the_restore_cannot_be_proven(tmp_path: Path, monkeypatch):
    """An unprovable restore must name the state instead of pretending the module is clean."""
    path = _module_file(tmp_path)
    original = path.read_bytes()
    real_write_bytes = Path.write_bytes

    def every_target_write_fails(self, data):
        if self == path:
            with self.open("wb") as fh:
                fh.write(data[:10])
            raise OSError("No space left on device")
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", every_target_write_fails)

    with pytest.raises(RuntimeError) as excinfo:
        pilot._mount_visible_source(path)

    message = str(excinfo.value)
    assert "the restore could not be proven" in message
    assert "is in an unknown state" in message
    assert str(_backup_of(path)) in message
    assert _backup_of(path).read_bytes() == original


def test_a_leftover_backup_error_names_the_path_and_the_operator_repair(tmp_path: Path):
    """A crash while the backup was written leaves a partial file an operator must clear."""
    path = _module_file(tmp_path)
    first = pilot._mount_visible_source(path)
    backup = Path(first["backup_path"])

    with pytest.raises(RuntimeError) as excinfo:
        pilot._mount_visible_source(path)

    message = str(excinfo.value)
    assert str(backup) in message
    assert str(path) in message
    assert "not proven complete" in message
    assert f"delete {backup}" in message


# --- Defect 5: a cancellation inside the mount must still restore ---------------


def test_mount_restores_the_module_when_the_post_write_digest_is_cancelled(
    tmp_path: Path, monkeypatch
):
    """A Ctrl-C is a ``BaseException``, so the restore has to run before it propagates.

    ``_visible_source_mount`` calls the mount before its ``yield``, so a
    cancellation during mount setup never reaches the caller's ``finally`` and
    the installed module would stay carrying the candidate with the backup
    beside it.
    """
    path = _module_file(tmp_path)
    original = path.read_bytes()
    real_sha256_file = pilot._sha256_file
    digests = {"n": 0}

    def cancelled_digest(p: Path) -> str:
        digests["n"] += 1
        if digests["n"] == 2:  # the parent digest, then the digest of what was written
            raise KeyboardInterrupt
        return real_sha256_file(p)

    monkeypatch.setattr(pilot, "_sha256_file", cancelled_digest)

    with pytest.raises(KeyboardInterrupt):
        pilot._mount_visible_source(path)

    # The backup is unlinked only after the restored digest matches the pre-mount
    # one, so its absence proves the restore was verified and not merely written.
    assert path.read_bytes() == original
    assert not _backup_of(path).exists()


# --- Defect 6: an already-visible module must not be perturbed twice -----------


def test_mount_refuses_a_module_that_already_carries_the_visible_perturbation(tmp_path: Path):
    """The anchor is a prefix of the perturbation, so a second mount applies it twice.

    The cold arm would then measure a candidate the hot arm never measured, and
    ``_require_visible_source`` accepts it because the recorded parent source is
    the pre-mounted text.
    """
    path = tmp_path / "scheduling_minimax_h3_euler_ancestral.py"
    path.write_text(pilot._make_visible_source(PARENT_SOURCE), encoding="utf-8")
    original = path.read_bytes()

    with pytest.raises(RuntimeError) as excinfo:
        pilot._mount_visible_source(path)

    message = str(excinfo.value)
    assert "already contains the visible perturbation" in message
    assert str(path) in message
    assert "--mount-visible-source" in message
    assert path.read_bytes() == original
    assert not _backup_of(path).exists()


@pytest.mark.parametrize(
    ("arm_name", "start"),
    [
        (
            "cold-parent-1",
            lambda out: pilot.run_cold_arm(
                "/models/MiniMax-H3", out, "cold-parent-1", request_fields={}
            ),
        ),
        ("hot", lambda out: pilot.run_hot_arm("/models/MiniMax-H3", out, request_fields={})),
        (
            "graph-refusal",
            lambda out: pilot.run_graph_refusal_arm("/models/MiniMax-H3", out),
        ),
        (
            "fault-isolation",
            lambda out: pilot.run_fault_isolation_arm("/models/MiniMax-H3", out, request_fields={}),
        ),
    ],
)
def test_every_arm_refuses_to_start_while_a_leftover_parent_backup_exists(
    tmp_path: Path, monkeypatch, arm_name: str, start
):
    """An un-restored mount means the installed module may still carry the candidate.

    A ``cold-parent-*`` arm would record that candidate as the parent, and the
    offline auditor only compares the digests the arms recorded, so the whole
    parity baseline would be wrong with nothing downstream noticing.
    """
    path = _module_file(tmp_path)
    backup = _backup_of(path)
    backup.write_bytes(path.read_bytes())
    monkeypatch.setattr(pilot, "_resolve_module_file", lambda module: path)
    out = tmp_path / f"{arm_name}-out"

    with pytest.raises(RuntimeError) as excinfo:
        start(out)

    message = str(excinfo.value)
    assert f"{arm_name} refused to start" in message
    assert str(backup) in message
    assert f"delete {backup}" in message
    assert not out.exists()
    assert backup.is_file()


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


# --- Defect 7: a cancellation at the mount handoff must still restore ---------


def test_visible_source_mount_restores_when_the_handoff_is_cancelled(tmp_path: Path, monkeypatch):
    """A cancellation between the proven digest and the ``yield`` must still restore.

    The mount used to finish inside ``_mount_visible_source`` and hand its record
    back to ``_visible_source_mount``, which only then entered its ``try``. An
    interrupt delivered in that gap ran after the mount's own cleanup and before
    the caller's ``finally``, so the candidate stayed installed and the exclusive
    backup made every later arm refuse to start.
    """
    path = _module_file(tmp_path)
    original = path.read_bytes()
    monkeypatch.setattr(pilot, "_resolve_module_file", lambda module: path)
    real_mount = pilot._mount_visible_source
    cancel = KeyboardInterrupt()
    mounted: dict = {}
    body = {"ran": False}

    def mount_then_cancel(*args, **kwargs):
        mounted["record"] = real_mount(*args, **kwargs)
        raise cancel

    monkeypatch.setattr(pilot, "_mount_visible_source", mount_then_cancel)

    with pytest.raises(KeyboardInterrupt) as excinfo:
        with pilot._visible_source_mount(True, module="pkg.mod"):
            body["ran"] = True

    assert body["ran"] is False
    assert excinfo.value is cancel
    # The cancellation really landed after the candidate had been installed and
    # its digest proven, so this is the handoff window and not the write window.
    record = mounted["record"]
    assert record["mounted_sha256"] is not None
    assert record["mounted_sha256"] != record["parent_sha256"]
    # The installed module carries the parent again and no backup is left, so a
    # later arm is not sent to repair an installation that was never damaged.
    assert path.read_bytes() == original
    assert not _backup_of(path).exists()
    # The backup is unlinked only after the restored digest matches the pre-mount
    # one, so its absence proves the restore was verified and not merely written.
    assert record["restore_verified"] is True
    assert record["restored_sha256"] == record["parent_sha256"]


def test_visible_source_mount_reports_a_backup_that_vanishes_inside_the_body(
    tmp_path: Path, monkeypatch
):
    """A backup removed after a successful mount must not be passed over silently.

    The outer scope used to gate its restore on the backup still being on disk,
    so a backup that disappeared inside the ``with`` body skipped the cleanup
    entirely: the context returned normally, ``restore_verified`` stayed false
    and the candidate stayed installed. No backup is left for the next arm's
    leftover-backup gate to find, so that arm would read the candidate as its
    parent baseline.
    """
    path = _module_file(tmp_path)
    monkeypatch.setattr(pilot, "_resolve_module_file", lambda module: path)

    with pytest.raises(RuntimeError) as excinfo:
        with pilot._visible_source_mount(True, module="pkg.mod") as record:
            Path(record["backup_path"]).unlink()

    message = str(excinfo.value)
    assert "visible-source cleanup failed" in message
    assert "pkg.mod" in message
    assert str(path) in message
    assert str(_backup_of(path)) in message
    # The mount succeeded, so the scope owns the installation and has to say it
    # could not put the parent back rather than exit as if it had.
    assert record["visible_source_mounted"] is True
    assert record["restore_verified"] is False
    assert record["restored_sha256"] is None
    assert pilot.VISIBLE_PERTURBATION in path.read_text(encoding="utf-8")
    assert not _backup_of(path).exists()
# --- #1138: the CUDA contract runs four independent cold parents -----------------


def test_cli_accepts_any_cold_parent_arm(monkeypatch, tmp_path: Path):
    """cold-parent-N runs through the same cold-arm path, topology and witness policy."""
    captured: dict = {}

    def fake_cold_arm(model, out, arm_name, **kwargs):
        captured["arm"] = arm_name
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(pilot, "run_cold_arm", fake_cold_arm)
    argv = ["--model", "/models/H3", "--output", str(tmp_path)]

    for arm in ("cold-parent-1", "cold-parent-2", "cold-parent-3", "cold-parent-4"):
        assert pilot.main(["--arm", arm, *argv]) == 0
        assert captured["arm"] == arm
        assert captured["mount_visible_source"] is False


def test_cli_refuses_an_arm_that_is_not_a_cold_parent_number(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(pilot, "run_cold_arm", _refuse_to_start)

    for arm in ("cold-parent-0", "cold-parent-01", "cold-parent-x", "cold-parent-"):
        with pytest.raises(SystemExit) as excinfo:
            pilot.main(["--arm", arm, "--model", "/models/H3", "--output", str(tmp_path)])
        assert excinfo.value.code == 2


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


# --- Defect 3: an HSDP arm must declare the mesh it is audited against ----------


def _arm_argv(tmp_path: Path, *extra: str) -> list[str]:
    return ["--arm", "hot", "--model", "/models/H3", "--output", str(tmp_path), *extra]


def _refuse_to_start(*args, **kwargs):
    raise AssertionError("the arm must not start")


def test_build_config_refuses_hsdp_without_an_explicit_shard_size():
    with pytest.raises(ValueError, match="--hsdp-shard-size"):
        pilot._build_config("/models/MiniMax-H3", num_gpus=4, use_hsdp=True)


def test_build_config_refuses_an_hsdp_mesh_that_does_not_fill_num_gpus():
    with pytest.raises(ValueError, match="does not fill num_gpus"):
        pilot._build_config(
            "/models/MiniMax-H3",
            num_gpus=4,
            use_hsdp=True,
            hsdp_shard_size=2,
            hsdp_replicate_size=4,
        )


def test_build_config_keeps_every_non_hsdp_path_unchanged():
    default_cfg = pilot._build_config("/models/MiniMax-H3")
    assert "use_hsdp" not in default_cfg.engine_args
    assert "hsdp_shard_size" not in default_cfg.engine_args

    # Sizes without --use-hsdp stay a plain pass-through into engine_args.
    passthrough = pilot._build_config(
        "/models/MiniMax-H3", num_gpus=4, hsdp_shard_size=2, hsdp_replicate_size=4
    )
    assert passthrough.engine_args["hsdp_shard_size"] == 2
    assert passthrough.engine_args["hsdp_replicate_size"] == 4


def test_build_config_accepts_a_declared_hsdp_mesh():
    cfg = pilot._build_config(
        "/models/MiniMax-H3",
        device_prefix="cuda",
        num_gpus=4,
        ulysses_degree=4,
        use_hsdp=True,
        hsdp_shard_size=2,
        hsdp_replicate_size=2,
        offload_mode="none",
    )
    assert cfg.engine_args["use_hsdp"] is True
    assert cfg.engine_args["hsdp_shard_size"] == 2
    assert cfg.engine_args["hsdp_replicate_size"] == 2


def test_cli_refuses_an_hsdp_arm_without_a_shard_size(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(pilot, "run_hot_arm", _refuse_to_start)

    with pytest.raises(SystemExit) as excinfo:
        pilot.main(_arm_argv(tmp_path, "--num-gpus", "4", "--use-hsdp"))
    assert excinfo.value.code == 2


def test_cli_refuses_an_hsdp_mesh_that_does_not_fill_num_gpus(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(pilot, "run_hot_arm", _refuse_to_start)

    with pytest.raises(SystemExit) as excinfo:
        pilot.main(
            _arm_argv(
                tmp_path,
                "--num-gpus",
                "4",
                "--use-hsdp",
                "--hsdp-shard-size",
                "2",
                "--hsdp-replicate-size",
                "4",
            )
        )
    assert excinfo.value.code == 2


def test_cli_forwards_a_declared_hsdp_mesh(monkeypatch, tmp_path: Path):
    captured: dict = {}

    def fake_hot_arm(model, out, **kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(pilot, "run_hot_arm", fake_hot_arm)

    assert (
        pilot.main(
            _arm_argv(
                tmp_path,
                "--num-gpus",
                "4",
                "--use-hsdp",
                "--hsdp-shard-size",
                "4",
                "--hsdp-replicate-size",
                "1",
            )
        )
        == 0
    )
    assert captured["use_hsdp"] is True
    assert captured["hsdp_shard_size"] == 4
    assert captured["hsdp_replicate_size"] == 1


def test_recorded_topology_reports_the_engine_args_the_arm_launched_with():
    cfg = pilot._build_config(
        "/models/MiniMax-H3",
        device_prefix="cuda",
        num_gpus=4,
        ulysses_degree=4,
        use_hsdp=True,
        hsdp_shard_size=4,
        hsdp_replicate_size=1,
        offload_mode="none",
    )
    assert pilot._recorded_topology(
        cfg,
        device_prefix="cuda",
        num_gpus=4,
        ulysses_degree=4,
        ring_degree=1,
        offload_mode="none",
    ) == {
        "device_prefix": "cuda",
        "num_gpus": 4,
        "ulysses_degree": 4,
        "ring_degree": 1,
        "use_hsdp": True,
        "hsdp_shard_size": 4,
        "hsdp_replicate_size": 1,
        "offload_mode": "none",
    }


def test_recorded_topology_never_claims_a_factor_the_launcher_did_not_receive():
    cfg = pilot._build_config(
        "/models/MiniMax-H3",
        device_prefix="cuda",
        num_gpus=4,
        ulysses_degree=4,
        use_hsdp=True,
        hsdp_shard_size=4,
        hsdp_replicate_size=1,
        offload_mode="none",
    )
    del cfg.engine_args["hsdp_shard_size"]

    record = pilot._recorded_topology(
        cfg,
        device_prefix="cuda",
        num_gpus=4,
        ulysses_degree=4,
        ring_degree=1,
        offload_mode="none",
    )
    assert record["hsdp_shard_size"] is None
    assert record["use_hsdp"] is True


def test_recorded_topology_of_a_non_hsdp_arm_declares_no_hsdp():
    cfg = pilot._build_config("/models/MiniMax-H3")
    record = pilot._recorded_topology(
        cfg,
        device_prefix="npu",
        num_gpus=1,
        ulysses_degree=1,
        ring_degree=1,
        offload_mode="layer",
    )
    assert record["use_hsdp"] is False
    assert record["hsdp_shard_size"] is None
    assert record["hsdp_replicate_size"] is None
