"""CPU contracts for Ascend NPU qualification and backend-aware parallel-round reservation."""

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from inferrsi.apps.host.platforms import (
    _NPU_HEALTH_VALUES,
    PLATFORM_PROBES,
    PLATFORM_QUALIFIERS,
    PLATFORM_RESERVATION_ENV,
    _framed_cells,
    _is_npu_process_header,
    _npu_smi_records,
    get_platform_qualifier,
    inspect_ascend,
    inspect_device,
)
from inferrsi.apps.host.platforms.ascend import (
    _npu_smi_active_processes,
    _parse_npu_smi_devices,
    qualify_devices,
)
from inferrsi.apps.workflows.parallel_round import close_round, serve_ticket
from inferrsi.harness.executor.confinement import FixtureBackend
from inferrsi.harness.executor.device_lease import DeviceLease
from inferrsi.harness.manager import (
    _parallel_round as parallel_round_manager,
)
from inferrsi.harness.manager import (
    prepare_parallel_round,
    submit_parallel_ticket,
)
from inferrsi.harness.manager._parallel_round import RoundPlanError

WHEN = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
DEADLINE = "2026-12-08T13:00:00+00:00"


def _clock() -> datetime:
    return WHEN

# Sanitized real Atlas 800I A2 capture layout (npu-smi 26.0.rc1, 910B4-1, 5-column process table;
# synthetic PIDs and generic process names; parser fixture only, not live isolation evidence).
A2_910B4_CAPTURE = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 26.0.rc1                        Version: 26.0.rc1                                      |
+-----------------------+---------------+--------------------------------------------------------+
| NPU   Name            | Health        | Power(W)    Temp(C)          Hugepages-Usage(page)     |
| Chip                  | Bus-Id        | AICore(%)   Memory-Usage(MB) HBM-Usage(MB)             |
+=======================+===============+========================================================+
| 0     910B4-1         | OK            | 94.9        39               0    / 0                  |
| 0                     | 0000:C1:00.0  | 0           0    / 0         10781/ 65536              |
+=======================+===============+========================================================+
| 6     910B4-1         | OK            | 88.2        41               0    / 0                  |
| 0                     | 0000:41:00.0  | 0           0    / 0         3200 / 65536              |
+=======================+===============+========================================================+
| 7     910B4-1         | OK            | 89.6        43               0    / 0                  |
| 0                     | 0000:42:00.0  | 0           0    / 0         3474 / 65536              |
+=======================+===============+========================================================+
+-----------------------+---------------+--------------------------------------------------------+
| NPU  Chip   | Process id  | Process name | Process memory(MB) | Process id in container        |
+=======================+===============+========================================================+
| 0    0      | 10001       | worker_proc  | 7202               | NA                             |
+=======================+===============+========================================================+
| No running processes found in NPU 6                                                            |
+=======================+===============+========================================================+
| No running processes found in NPU 7                                                            |
+=======================+===============+========================================================+
"""

# Synthetic Atlas A3 dual-chip (910_9391) layout with Chip Phy-ID and 4-column process table.
A3_DUAL_CHIP_CAPTURE = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.2.0                               Version: 25.2.0                                   |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910_9391            | OK            | 180.0       42                0    / 0             |
| 0     0                   | 0000:C1:00.0  | 0           0    / 0          3000 / 65536         |
| 1     1                   | 0000:C2:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
| 1     910_9391            | OK            | 181.0       43                0    / 0             |
| 0     2                   | 0000:81:00.0  | 0           0    / 0          3000 / 65536         |
| 1     3                   | 0000:82:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 0       1                 | 20002         | vllm_worker              | 40960                   |
+===========================+===============+====================================================+
"""

MIXED_CHARACTERIZATION_CAPTURE = """\
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910_9391            | OK            | 90.0        38                0 / 0                |
| 0                         | 0000:C1:00.0  | 0           0 / 0             1024 / 65536         |
| 1     910 ProB            | WARNING       | 92.0        40                0 / 0                |
| 0                         | 0000:C2:00.0  | 0           0 / 0             1024 / 65536         |
| 2     910                 | OK            | 80.0        36                0 / 0                |
| 0                         | 0000:C3:00.0  | 0           0 / 0             1024 / 65536         |
| 3     910B3               | UNKNOWN       | 0.0         0                 0 / 0                |
| 0                         | NA            | 0           0 / 0             0 / 0                |
+===========================+===============+====================================================+
| NPU   Chip  | Process id  | Process name  | Process memory(MB)                                 |
+===========================+===============+====================================================+
| 9     910B3 | OK          | 99999         | 1024                                               |
+===========================+===============+====================================================+
"""


_REAL_SUBPROCESS_RUN = subprocess.run


def _ok_proc(stdout: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["npu-smi", "info"], 0, stdout, "")


def _patch_npu_smi(stdout: str):
    """Intercept only ``npu-smi`` calls so confined worker subprocesses still execute."""

    def _run(argv, *args, **kwargs):
        if argv and argv[0] == "npu-smi":
            return _ok_proc(stdout)
        return _REAL_SUBPROCESS_RUN(argv, *args, **kwargs)

    return patch("inferrsi.apps.host.platforms.ascend.subprocess.run", side_effect=_run)


def _probe_ok(stdout: str) -> dict:
    return {"argv": ["npu-smi", "info"], "returncode": 0, "stdout": stdout, "stderr": ""}


def test_platform_registry_separation_and_reexports():
    assert PLATFORM_QUALIFIERS is not PLATFORM_PROBES
    assert set(PLATFORM_QUALIFIERS) == {"cuda", "ascend", "musa"}
    assert PLATFORM_RESERVATION_ENV == {
        "cuda": "CUDA_VISIBLE_DEVICES",
        "ascend": "ASCEND_RT_VISIBLE_DEVICES",
        "musa": "MUSA_VISIBLE_DEVICES",
    }
    qualifier, env_var = get_platform_qualifier("ascend")
    assert qualifier is qualify_devices
    assert env_var == "ASCEND_RT_VISIBLE_DEVICES"
    with pytest.raises(ValueError, match="not supported for backend"):
        get_platform_qualifier("rocm")
    assert callable(_framed_cells)
    assert callable(_is_npu_process_header)
    assert "ok" in _NPU_HEALTH_VALUES
    assert "unknown" not in _NPU_HEALTH_VALUES


def test_inspect_ascend_characterization_preserves_existing_contract():
    records = _npu_smi_records(MIXED_CHARACTERIZATION_CAPTURE)
    assert records == [
        {"id": "0", "name": "910_9391"},
        {"id": "1", "name": "910 ProB"},
        {"id": "2", "name": "910"},
    ]
    facts = inspect_device(
        "ascend",
        device_ids=("0",),
        device_model="910_9391",
        command=lambda argv: _probe_ok(MIXED_CHARACTERIZATION_CAPTURE),
    )
    assert facts["status"] == "available"
    assert facts["selection_verified"] is True
    assert facts["devices"] == records

    missing_unknown = inspect_ascend(
        device_ids=("3",),
        device_model="910B3",
        command=lambda argv: _probe_ok(MIXED_CHARACTERIZATION_CAPTURE),
    )
    assert missing_unknown["selection_verified"] is False


def test_a2_910b4_real_layout_qualifies_idle_and_rejects_busy(monkeypatch):
    procs = _npu_smi_active_processes(A2_910B4_CAPTURE)
    assert procs == [
        {
            "npu_id": "0",
            "chip_id": "0",
            "pid": "10001",
            "process_name": "worker_proc",
            "memory_mb": "7202",
        }
    ]

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "6,7")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(A2_910B4_CAPTURE),
    ):
        selected = qualify_devices(count=2, device_model="Ascend 910B4-1")
    assert [item["id"] for item in selected] == ["6", "7"]
    assert all(item["health"] == "OK" for item in selected)

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(A2_910B4_CAPTURE),
    ):
        with pytest.raises(ValueError, match="already has a compute process"):
            qualify_devices(count=1, device_model="910B4-1")


def test_a3_dual_chip_phy_id_and_per_chip_process_exclusivity(monkeypatch):
    parsed = _parse_npu_smi_devices(A3_DUAL_CHIP_CAPTURE)
    assert [(d["id"], d["npu_id"], d["chip_id"], d["name"]) for d in parsed] == [
        ("0", "0", "0", "910_9391"),
        ("1", "0", "1", "910_9391"),
        ("2", "1", "0", "910_9391"),
        ("3", "1", "1", "910_9391"),
    ]

    # Chip 0 on NPU 0 (Phy-ID 0) is idle even while Chip 1 on NPU 0 (Phy-ID 1) is busy.
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,2")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(A3_DUAL_CHIP_CAPTURE),
    ):
        selected = qualify_devices(count=2, device_model="910_9391")
    assert [item["id"] for item in selected] == ["0", "2"]

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "1")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(A3_DUAL_CHIP_CAPTURE),
    ):
        with pytest.raises(ValueError, match="already has a compute process"):
            qualify_devices(count=1, device_model="910_9391")


def test_a3_dual_chip_identity_is_row_order_invariant(monkeypatch):
    reordered = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.2.0                               Version: 25.2.0                                   |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 1     910_9391            | OK            | 181.0       43                0    / 0             |
| 1     3                   | 0000:82:00.0  | 0           0    / 0          3000 / 65536         |
| 0     2                   | 0000:81:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
| 0     910_9391            | OK            | 180.0       42                0    / 0             |
| 1     1                   | 0000:C2:00.0  | 0           0    / 0          3000 / 65536         |
| 0     0                   | 0000:C1:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 0       1                 | 20002         | vllm_worker              | 40960                   |
+===========================+===============+====================================================+
"""
    forward_map = {
        d["id"]: (d["npu_id"], d["chip_id"], d["name"])
        for d in _parse_npu_smi_devices(A3_DUAL_CHIP_CAPTURE)
    }
    reordered_map = {
        d["id"]: (d["npu_id"], d["chip_id"], d["name"])
        for d in _parse_npu_smi_devices(reordered)
    }
    assert reordered_map == forward_map

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,2")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(reordered),
    ):
        selected = qualify_devices(count=2, device_model="910_9391")
    assert [(d["id"], d["npu_id"], d["chip_id"]) for d in selected] == [
        ("0", "0", "0"),
        ("2", "1", "0"),
    ]


@pytest.mark.parametrize(
    "unmapped_capture",
    [
        # Multi-chip table without Phy-ID column
        """\
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910_9391            | OK            | 180.0       42                0 / 0                |
| 0                         | 0000:C1:00.0  | 0           0 / 0             3000 / 65536         |
| 1                         | 0000:C2:00.0  | 0           0 / 0             3000 / 65536         |
+===========================+===============+====================================================+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
""",
        # Multi-chip table with Phy-ID header but NA physical ID on one chip
        A3_DUAL_CHIP_CAPTURE.replace(
            "| 1     3                   |",
            "| 1     NA                  |",
        ),
        # Multi-chip table with duplicate Phy-ID across chips
        A3_DUAL_CHIP_CAPTURE.replace(
            "| 1     3                   |",
            "| 1     2                   |",
        ),
    ],
)
def test_multichip_without_unambiguous_phy_id_fails_closed_and_allocates_nothing(
    tmp_path, monkeypatch, unmapped_capture
):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(unmapped_capture),
    ):
        with pytest.raises(ValueError, match="lacks unambiguous physical device IDs"):
            qualify_devices(count=1, device_model="910_9391")

    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare_parallel_round(
        _round_spec(backend="ascend", device_ids=["0", "2"], device_model="910_9391"),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    with _patch_npu_smi(unmapped_capture):
        queued = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
    assert queued["status"] == "queued"
    assert "lacks unambiguous physical device IDs" in queued["reason"]
    assert not (round_dir / "ledgers").exists()
    assert not (round_dir / "results").exists()
    DeviceLease(round_dir / "leases").acquire("0").release()


def test_conflicting_duplicate_npu_chip_source_key_fails_closed_without_allocation(
    tmp_path, monkeypatch
):
    # Distinct Phy-IDs (0 and 1) mapped onto the same (NPU 0, Chip 0) violate one-to-one identity.
    conflicting = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.2.0                               Version: 25.2.0                                   |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910_9391            | OK            | 180.0       42                0    / 0             |
| 0     0                   | 0000:C1:00.0  | 0           0    / 0          3000 / 65536         |
| 0     1                   | 0000:C2:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
"""
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(conflicting),
    ):
        with pytest.raises(ValueError, match="Conflicting duplicate \\(NPU, Chip\\) source keys"):
            qualify_devices(count=1, device_model="910_9391")

    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare_parallel_round(
        _round_spec(backend="ascend", device_ids=["0", "1"], device_model="910_9391"),
        incumbent,
        round_dir,
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    with _patch_npu_smi(conflicting):
        queued = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
    assert queued["status"] == "queued"
    assert "Conflicting duplicate (NPU, Chip) source keys" in queued["reason"]
    assert not (round_dir / "ledgers").exists()
    assert not (round_dir / "results").exists()
    DeviceLease(round_dir / "leases").acquire("0").release()


def test_five_column_split_npu_chip_process_table_rejects_busy(monkeypatch):
    capture = """\
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B1               | OK            | 90.0        38                0 / 0                |
| 0                         | 0000:C1:00.0  | 0           0 / 0             1024 / 65536         |
+===========================+===============+====================================================+
| NPU | Chip | Process id | Process name | Process memory(MB) |
+===========================+===============+====================================================+
| 0   | 0    | 30003      | train_worker | 20480              |
+===========================+===============+====================================================+
"""
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(capture),
    ):
        with pytest.raises(ValueError, match="already has a compute process"):
            qualify_devices(count=1, device_model="910B1")


@pytest.mark.parametrize("health", ["WARNING", "UNKNOWN", "ALARM", "CRITICAL", "GENERAL"])
def test_qualify_devices_accepts_ok_only_and_rejects_all_non_ok_health(monkeypatch, health):
    capture = A2_910B4_CAPTURE.replace(
        "| 7     910B4-1         | OK            |",
        f"| 7     910B4-1         | {health:<13} |",
    )
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "7")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(capture),
    ):
        with pytest.raises(ValueError, match="require OK"):
            qualify_devices(count=1, device_model="910B4-1")


def test_qualify_devices_fails_closed_when_process_table_is_missing(monkeypatch):
    truncated = A2_910B4_CAPTURE.split("| NPU  Chip")[0]
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "7")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(truncated),
    ):
        with pytest.raises(ValueError, match="missing the process table"):
            qualify_devices(count=1, device_model="910B4-1")


def test_qualify_devices_enforces_whole_sku_and_official_env_var_only(monkeypatch):
    # Legacy alias ASCEND_VISIBLE_DEVICES is intentionally ignored.
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "7")
    with pytest.raises(ValueError, match="ASCEND_RT_VISIBLE_DEVICES"):
        qualify_devices(count=1, device_model="910B4-1")

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "7")
    with patch(
        "inferrsi.apps.host.platforms.ascend.subprocess.run",
        return_value=_ok_proc(A2_910B4_CAPTURE),
    ):
        with pytest.raises(ValueError, match="must all be 910"):
            qualify_devices(count=1, device_model="910")


def _sum_tree(root: Path, a: str, b: str) -> None:
    knobs = root / "knobs"
    knobs.mkdir(parents=True, exist_ok=True)
    (knobs / "a.txt").write_text(a, encoding="utf-8")
    (knobs / "b.txt").write_text(b, encoding="utf-8")
    (root / "eval.py").write_text(
        "import json, os, pathlib, sys\n"
        "assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES') in {'6', '7'}\n"
        "assert 'CUDA_VISIBLE_DEVICES' not in os.environ\n"
        "a = float(pathlib.Path('knobs/a.txt').read_text())\n"
        "b = float(pathlib.Path('knobs/b.txt').read_text())\n"
        "body = {'metrics': {'latency_ms': a + b}, 'synthetic': True}\n"
        "pathlib.Path(sys.argv[1]).write_text(json.dumps(body))\n",
        encoding="utf-8",
    )


def _round_spec(**overrides) -> dict:
    spec = {
        "round_id": "r-ascend-01",
        "incumbent_id": "inc-01",
        "device_ids": ["6", "7"],
        "device_model": "910B4-1",
        "env": {"ASCEND_RT_VISIBLE_DEVICES": "{device}"},
        "metric": {"name": "latency_ms", "better": "lower"},
        "build": [sys.executable, "-c", "open('build-stamp', 'w').write('ok')"],
        "trial": [sys.executable, "eval.py", "{result}"],
        "validation": [
            sys.executable,
            "-c",
            "import os; assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES') in {'6', '7'}",
        ],
        "protected": ["eval.py"],
        "lanes": [
            {
                "id": "L1",
                "entry": "e1",
                "plane": "model",
                "globs": ["knobs/a.txt"],
                "cap": 2,
                "per_attempt_worst_case": 1,
                "deadline_utc": DEADLINE,
                "device_count": 1,
            }
        ],
    }
    spec.update(overrides)
    return spec


def test_cuda_plan_omits_backend_and_preserves_exact_round_digest(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    base_spec = _round_spec(env={"CUDA_VISIBLE_DEVICES": "{device}"}, device_model="L20X")

    dir_omitted = tmp_path / "r-omitted"
    dir_cuda = tmp_path / "r-cuda"
    dir_ascend = tmp_path / "r-ascend"

    plan_omitted = prepare_parallel_round(base_spec, incumbent, dir_omitted)
    plan_cuda = prepare_parallel_round({**base_spec, "backend": "cuda"}, incumbent, dir_cuda)
    plan_ascend = prepare_parallel_round(
        _round_spec(backend="ascend"), incumbent, dir_ascend
    )

    assert "backend" not in plan_omitted
    assert "backend" not in plan_cuda
    assert plan_omitted["round_digest"] == plan_cuda["round_digest"]
    assert (dir_omitted / "round-plan.json").read_bytes() == (
        dir_cuda / "round-plan.json"
    ).read_bytes()
    assert plan_ascend["backend"] == "ascend"

    with pytest.raises(RoundPlanError, match="backend must be a non-empty string"):
        prepare_parallel_round({**base_spec, "backend": "   "}, incumbent, tmp_path / "r-bad")


@pytest.mark.parametrize(
    ("spec_overrides", "expected_reason"),
    [
        ({"backend": "rocm"}, "not supported for backend: rocm"),
        ({"backend": "ascend", "device_model": None}, "requires device_model"),
        ({"backend": "ascend", "env": {}}, "ASCEND_RT_VISIBLE_DEVICES"),
        (
            {"backend": "ascend", "env": {"ASCEND_RT_VISIBLE_DEVICES": "6"}},
            "ASCEND_RT_VISIBLE_DEVICES",
        ),
    ],
)
def test_unknown_backend_and_incomplete_ascend_plans_fail_closed_without_allocating(
    tmp_path, spec_overrides, expected_reason
):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare_parallel_round(_round_spec(**spec_overrides), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    served = serve_ticket(
        round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
    )
    assert served["status"] == "rejected"
    assert expected_reason in served["reason"]
    assert not (round_dir / "leases").exists()
    assert not (round_dir / "ledgers").exists()
    assert not (round_dir / "results").exists()

    closed = close_round(
        round_dir, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
    )
    assert closed["status"] == "refused"
    assert expected_reason in closed["reason"]
    assert not (round_dir / "close.json").exists()
    assert not (round_dir / "leases").exists()


def test_ascend_device_identity_mismatch_allocates_nothing(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare_parallel_round(
        _round_spec(backend="ascend", device_model="910B3"), incumbent, round_dir
    )
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "cuda-untouched")

    with _patch_npu_smi(A2_910B4_CAPTURE):
        queued = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
    assert queued["status"] == "queued"
    assert "must all be 910B3" in queued["reason"]
    assert not (round_dir / "ledgers").exists()
    assert not (round_dir / "results").exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "cuda-untouched"
    DeviceLease(round_dir / "leases").acquire("6").release()

    # Also verify close_round allocates nothing when device identity mismatches at close time.
    close_dir = tmp_path / "round-close-mismatch"
    prepare_parallel_round(_round_spec(backend="ascend"), incumbent, close_dir)
    t2 = submit_parallel_ticket(close_dir, "L1", incumbent, work, now=WHEN)["ticket"]
    with _patch_npu_smi(A2_910B4_CAPTURE):
        measured = serve_ticket(
            close_dir, t2, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
    assert measured["status"] == "measured"
    assert measured["verdict"] == "PASS"

    mismatched_capture = A2_910B4_CAPTURE.replace("910B4-1", "910B3  ")
    with _patch_npu_smi(mismatched_capture):
        closed = close_round(
            close_dir, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
    assert closed["status"] == "queued"
    assert "must all be 910B4-1" in closed["reason"]
    assert not (close_dir / "close.json").exists()
    assert not (close_dir / "gate.json").exists()
    assert not (close_dir / "candidates" / "joint-close").exists()
    DeviceLease(close_dir / "leases").acquire("6").release()
    DeviceLease(close_dir / "leases").acquire("7").release()


def test_ascend_serve_and_close_pass_matching_worker_env_to_confined_execute(
    tmp_path, monkeypatch
):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    prepare_parallel_round(_round_spec(backend="ascend"), incumbent, round_dir)
    work = tmp_path / "work"
    _sum_tree(work, "8", "10")
    ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "cuda-untouched")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    real_confined = parallel_round_manager.confined_execute
    real_qualify = qualify_devices
    qualified_envs: list[tuple[str, str | None, str | None]] = []
    worker_envs: list[dict[str, str]] = []

    def spy_qualify(*, count: int, device_model: str):
        qualified_envs.append(
            (
                device_model,
                os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
        )
        return real_qualify(count=count, device_model=device_model)

    def spy_confined(*args, **kwargs):
        worker_envs.append(dict(kwargs.get("env") or {}))
        return real_confined(*args, **kwargs)

    monkeypatch.setitem(PLATFORM_QUALIFIERS, "ascend", spy_qualify)
    monkeypatch.setattr(parallel_round_manager, "confined_execute", spy_confined)

    with _patch_npu_smi(A2_910B4_CAPTURE):
        measured = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
        assert measured["status"] == "measured"
        assert measured["verdict"] == "PASS"
        assert measured["devices"] == ["6"]
        assert qualified_envs == [("910B4-1", "6", "cuda-untouched")]
        assert worker_envs and all(
            env == {"ASCEND_RT_VISIBLE_DEVICES": "6"} for env in worker_envs
        )
        assert "ASCEND_RT_VISIBLE_DEVICES" not in os.environ
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "cuda-untouched"

        qualified_envs.clear()
        worker_envs.clear()

        closed = close_round(
            round_dir, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
        assert closed["status"] == "closed"
        assert closed["accepted"] is True
        assert qualified_envs == [
            ("910B4-1", "6", "cuda-untouched"),
            ("910B4-1", "7", "cuda-untouched"),
        ]
        # Both replicas receive the exact reserved Ascend device map in confined_execute.
        assert worker_envs
        assert {env["ASCEND_RT_VISIBLE_DEVICES"] for env in worker_envs} == {"6", "7"}
        assert all(set(env.keys()) == {"ASCEND_RT_VISIBLE_DEVICES"} for env in worker_envs)
        assert "ASCEND_RT_VISIBLE_DEVICES" not in os.environ
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "cuda-untouched"
