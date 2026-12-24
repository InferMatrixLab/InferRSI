"""CPU contracts for Ascend Phy-ID, Bus-Id, topology projection, and version provenance."""

import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from inferrsi.apps.host.commands import probe_command
from inferrsi.apps.host.inspection import _probe_cann_version, inspect_environment
from inferrsi.apps.host.platforms import inspect_ascend

A2_INFO = """\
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
"""

A2_TOPO = """\
        NPU0       NPU6       NPU7
NPU0    X          SYS        SYS
NPU6    SYS        X          HCCS
NPU7    SYS        HCCS       X
"""

A3_INFO = """\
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
| 2     910_9391            | OK            | 179.0       41                0    / 0             |
| 0     4                   | 0000:41:00.0  | 0           0    / 0          3000 / 65536         |
| 1     5                   | 0000:42:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
| 3     910_9391            | OK            | 182.0       44                0    / 0             |
| 0     6                   | 0000:01:00.0  | 0           0    / 0          3000 / 65536         |
| 1     7                   | 0000:02:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
"""

A3_TOPO = """\
        NPU0       NPU1       NPU2       NPU3
NPU0    X          HCCS       HCCS_SW    SYS
NPU1    HCCS       X          SYS        HCCS_SW
NPU2    HCCS_SW    SYS        X          HCCS
NPU3    SYS        HCCS_SW    HCCS       X
"""


def _ascend_command(info_stdout: str, topo_stdout: str = "", *, topo_rc: int = 0):
    def _cmd(argv: list[str]) -> dict:
        if argv == ["npu-smi", "info"]:
            return {"argv": argv, "returncode": 0, "stdout": info_stdout, "stderr": ""}
        if argv == ["npu-smi", "info", "-t", "topo"]:
            return {"argv": argv, "returncode": topo_rc, "stdout": topo_stdout, "stderr": ""}
        raise AssertionError(f"Unexpected command: {argv!r}")

    return _cmd


def test_single_chip_910b_provenance_driver_bus_id_memory_and_identity_topo():
    device = inspect_ascend(
        device_ids=("6", "7"),
        device_model="910B4-1",
        command=_ascend_command(A2_INFO, A2_TOPO),
    )

    assert device["status"] == "available"
    assert device["selection_verified"] is True
    assert device["driver_version"] == "26.0.rc1"
    assert device["devices"] == [
        {"id": "0", "name": "910B4-1"},
        {"id": "6", "name": "910B4-1"},
        {"id": "7", "name": "910B4-1"},
    ]
    assert device["phy_devices"] == [
        {
            "id": "0",
            "name": "910B4-1",
            "health": "OK",
            "driver_version": "26.0.rc1",
            "phy_id": "0",
            "npu_id": "0",
            "chip_id": "0",
            "model": "910B4-1",
            "bus_id": "0000:C1:00.0",
            "memory_total_mb": 65536,
        },
        {
            "id": "6",
            "name": "910B4-1",
            "health": "OK",
            "driver_version": "26.0.rc1",
            "phy_id": "6",
            "npu_id": "6",
            "chip_id": "0",
            "model": "910B4-1",
            "bus_id": "0000:41:00.0",
            "memory_total_mb": 65536,
        },
        {
            "id": "7",
            "name": "910B4-1",
            "health": "OK",
            "driver_version": "26.0.rc1",
            "phy_id": "7",
            "npu_id": "7",
            "chip_id": "0",
            "model": "910B4-1",
            "bus_id": "0000:42:00.0",
            "memory_total_mb": 65536,
        },
    ]
    assert device["phy_topology_parsed"] == {
        "status": "observed",
        "projection": "identity",
        "source": "native_npu_topo",
        "devices": ["0", "6", "7"],
        "matrix": {
            "0": {"0": "X", "6": "SYS", "7": "SYS"},
            "6": {"0": "SYS", "6": "X", "7": "HCCS"},
            "7": {"0": "SYS", "6": "HCCS", "7": "X"},
        },
    }

    missing_banner_and_bus = (
        A2_INFO.replace("Version: 26.0.rc1", "Version: NA")
        .replace("0000:41:00.0", "NA          ")
        .replace("OK", "Warning", 1)
    )
    partial = inspect_ascend(
        device_ids=("6",),
        device_model="910B4-1",
        command=_ascend_command(missing_banner_and_bus, A2_TOPO),
    )
    assert partial["driver_version"] is None
    assert all(item["driver_version"] is None for item in partial["phy_devices"])
    assert partial["phy_devices"][0]["health"] == "WARNING"
    assert partial["phy_devices"][1]["bus_id"] is None


def test_dual_chip_a3_phy_devices_projected_sio_topology_and_row_order_invariance():
    device = inspect_ascend(
        device_ids=("0", "1"),
        device_model="910_9391",
        command=_ascend_command(A3_INFO, A3_TOPO),
    )

    assert device["driver_version"] == "25.2.0"
    assert [item["id"] for item in device["devices"]] == ["0", "1", "2", "3"]
    assert device["topology_parsed"]["devices"] == ["0", "1", "2", "3"]
    assert len(device["phy_devices"]) == 8
    assert device["phy_devices"][0] == {
        "id": "0",
        "name": "910_9391",
        "health": "OK",
        "driver_version": "25.2.0",
        "phy_id": "0",
        "npu_id": "0",
        "chip_id": "0",
        "model": "910_9391",
        "bus_id": "0000:C1:00.0",
        "memory_total_mb": 65536,
    }
    assert device["phy_devices"][7] == {
        "id": "7",
        "name": "910_9391",
        "health": "OK",
        "driver_version": "25.2.0",
        "phy_id": "7",
        "npu_id": "3",
        "chip_id": "1",
        "model": "910_9391",
        "bus_id": "0000:02:00.0",
        "memory_total_mb": 65536,
    }

    phy_topo = device["phy_topology_parsed"]
    assert phy_topo["status"] == "observed"
    assert phy_topo["projection"] == "package_to_phy"
    assert phy_topo["source"] == "projected_intra_package"
    assert phy_topo["intra_package_link"] == "SIO"
    assert phy_topo["devices"] == ["0", "1", "2", "3", "4", "5", "6", "7"]
    matrix = phy_topo["matrix"]
    for src in phy_topo["devices"]:
        assert matrix[src][src] == "X"
        for dst in phy_topo["devices"]:
            assert matrix[src][dst] == matrix[dst][src]
    assert matrix["0"]["1"] == "SIO"
    assert matrix["2"]["3"] == "SIO"
    assert matrix["4"]["5"] == "SIO"
    assert matrix["6"]["7"] == "SIO"
    assert matrix["0"]["2"] == "HCCS"
    assert matrix["1"]["4"] == "HCCS_SW"
    assert matrix["6"]["0"] == "SYS"
    assert matrix["6"]["4"] == "HCCS"
    assert matrix["7"]["3"] == "HCCS_SW"

    reordered = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.2.0                               Version: 25.2.0                                   |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 3     910_9391            | OK            | 182.0       44                0    / 0             |
| 1     7                   | 0000:02:00.0  | 0           0    / 0          3000 / 65536         |
| 0     6                   | 0000:01:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
| 2     910_9391            | OK            | 179.0       41                0    / 0             |
| 1     5                   | 0000:42:00.0  | 0           0    / 0          3000 / 65536         |
| 0     4                   | 0000:41:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
| 1     910_9391            | OK            | 181.0       43                0    / 0             |
| 1     3                   | 0000:82:00.0  | 0           0    / 0          3000 / 65536         |
| 0     2                   | 0000:81:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
| 0     910_9391            | OK            | 180.0       42                0    / 0             |
| 1     1                   | 0000:C2:00.0  | 0           0    / 0          3000 / 65536         |
| 0     0                   | 0000:C1:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
"""
    reordered_device = inspect_ascend(
        device_ids=("6", "7"),
        device_model="910_9391",
        command=_ascend_command(reordered, A3_TOPO),
    )
    by_id = sorted(reordered_device["phy_devices"], key=lambda item: item["id"])
    assert by_id == device["phy_devices"]
    assert reordered_device["phy_topology_parsed"] == phy_topo


def test_dual_chip_a3_selection_model_and_reason_align_with_phy_devices():
    ok = inspect_ascend(
        device_ids=("6", "7"),
        device_model="910_9391",
        command=_ascend_command(A3_INFO, A3_TOPO),
    )
    assert ok["status"] == "available"
    assert ok["selection_verified"] is True
    assert "reason" not in ok

    wrong_model = inspect_ascend(
        device_ids=("6", "7"),
        device_model="910B4-1",
        command=_ascend_command(A3_INFO, A3_TOPO),
    )
    assert wrong_model["status"] == "device_model_mismatch"
    assert wrong_model["selection_verified"] is False
    assert "910B4-1" in wrong_model["reason"]

    partial_missing = inspect_ascend(
        device_ids=("6", "9"),
        device_model="910_9391",
        command=_ascend_command(A3_INFO, A3_TOPO),
    )
    assert partial_missing["status"] == "tool_available"
    assert partial_missing["selection_verified"] is False
    assert partial_missing["reason"] == "Requested device IDs absent from npu-smi output: 9"

    mixed_a3 = A3_INFO.replace(
        "| 1     910_9391            | OK",
        "| 1     910_9362            | OK",
    )
    same_pkg = inspect_ascend(
        device_ids=("0", "1"),
        device_model="910_9391",
        command=_ascend_command(mixed_a3, A3_TOPO),
    )
    assert same_pkg["status"] == "available"
    assert same_pkg["selection_verified"] is True

    cross_pkg_mismatch = inspect_ascend(
        device_ids=("0", "2"),
        device_model="910_9391",
        command=_ascend_command(mixed_a3, A3_TOPO),
    )
    assert cross_pkg_mismatch["status"] == "device_model_mismatch"
    assert cross_pkg_mismatch["selection_verified"] is False


@pytest.mark.parametrize(
    "ambiguous_info",
    [
        """\
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910_9391            | OK            | 180.0       42                0 / 0                |
| 0                         | 0000:C1:00.0  | 0           0 / 0             3000 / 65536         |
| 1                         | 0000:C2:00.0  | 0           0 / 0             3000 / 65536         |
+===========================+===============+====================================================+
""",
        A3_INFO.replace("| 1     7                   |", "| 1     NA                  |"),
        A3_INFO.replace("| 1     7                   |", "| 1     6                   |"),
        A3_INFO.replace("| 1     1                   |", "| 0     1                   |"),
    ],
)
def test_ambiguous_multichip_tables_fail_closed(ambiguous_info):
    topo = "      NPU0\nNPU0  X\n" if "| 1     910_9391" not in ambiguous_info else A3_TOPO
    device = inspect_ascend(
        device_ids=("0",),
        device_model="910_9391",
        command=_ascend_command(ambiguous_info, topo),
    )
    assert device["phy_devices"] == []
    assert device["phy_topology_parsed"] is None


def test_non_dual_die_and_unobserved_topo_fail_closed_for_phy_projection():
    triple_die = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.2.0                               Version: 25.2.0                                   |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910_9391            | OK            | 180.0       42                0 / 0                |
| 0     0                   | 0000:C1:00.0  | 0           0 / 0             3000 / 65536         |
| 1     1                   | 0000:C2:00.0  | 0           0 / 0             3000 / 65536         |
| 2     2                   | 0000:C3:00.0  | 0           0 / 0             3000 / 65536         |
+===========================+===============+====================================================+
"""
    triple = inspect_ascend(
        device_ids=("0", "1", "2"),
        device_model="910_9391",
        command=_ascend_command(triple_die, "      NPU0\nNPU0  X\n"),
    )
    assert [item["phy_id"] for item in triple["phy_devices"]] == ["0", "1", "2"]
    assert triple["phy_topology_parsed"] is None

    failed_topo = inspect_ascend(
        device_ids=("6", "7"),
        device_model="910_9391",
        command=_ascend_command(A3_INFO, "", topo_rc=1),
    )
    assert failed_topo["topology_parsed"]["status"] == "unobserved"
    assert failed_topo["phy_topology_parsed"] is None


def test_inspect_environment_ascend_version_provenance_and_firmware_fail_closed():
    state = {
        "cann_stdout": json.dumps({"cann_version": "8.1.RC1"}),
        "cann_rc": 0,
        "board": {
            "0": (0, "\tSoftware Version : 25.2.0\n\tFirmware Version : 7.7.0.1.231\n"),
            "1": (0, "\tSoftware Version : 25.2.0\n\tFirmware Version : 7.7.0.1.231\n"),
            "2": (0, "\tSoftware Version : 25.2.0\n\tFirmware Version : 7.7.0.1.231\n"),
            "3": (0, "\tSoftware Version : 25.2.0\n\tFirmware Version : 7.7.0.1.231\n"),
        },
        "upgrade": {},
    }
    seen: list[list[str]] = []

    def command(argv: list[str]) -> dict:
        seen.append(list(argv))
        if "-c" in argv and "get_cann_version" in argv[-1]:
            return {
                "argv": argv,
                "returncode": state["cann_rc"],
                "stdout": state["cann_stdout"],
                "stderr": "",
            }
        if "-c" in argv:
            return {
                "argv": argv,
                "returncode": 0,
                "stdout": json.dumps(
                    {
                        "python": "3.11.10",
                        "packages": {
                            "torch": "2.5.1",
                            "vllm": "0.8.5",
                            "vllm-ascend": "0.8.5rc1",
                            "torch-npu": "2.5.1",
                        },
                    }
                ),
                "stderr": "",
            }
        if argv == ["npu-smi", "info"]:
            return {"argv": argv, "returncode": 0, "stdout": A3_INFO, "stderr": ""}
        if argv == ["npu-smi", "info", "-t", "topo"]:
            return {"argv": argv, "returncode": 0, "stdout": A3_TOPO, "stderr": ""}
        if argv[:5] == ["npu-smi", "info", "-t", "board", "-i"]:
            rc, out = state["board"].get(argv[5], (1, ""))
            return {"argv": argv, "returncode": rc, "stdout": out, "stderr": ""}
        if argv[:5] == ["npu-smi", "upgrade", "-b", "firmware", "-i"]:
            rc, out = state["upgrade"].get(argv[5], (1, ""))
            return {"argv": argv, "returncode": rc, "stdout": out, "stderr": ""}
        raise AssertionError(f"Unexpected command: {argv!r}")

    with (
        patch("inferrsi.apps.host.inspection.platform.platform", return_value="Linux-test"),
        patch.object(
            subprocess, "run", side_effect=AssertionError("Direct subprocess.run forbidden")
        ),
    ):
        report = inspect_environment(
            ".",
            None,
            "ascend",
            device_ids=("6", "7"),
            device_model="910_9391",
            python="py-ascend",
            command=command,
            snapshot=lambda _: {"available": True},
        )
        assert report["device"]["status"] == "available"
        assert report["device"]["selection_verified"] is True
        assert report["target_python"]["environment"]["packages"]["vllm-ascend"] == "0.8.5rc1"
        assert report["ascend"] == {
            "cann_version": "8.1.RC1",
            "firmware_version": "7.7.0.1.231",
            "driver_version": "25.2.0",
        }
        assert ["npu-smi", "info", "-t", "board", "-i", "3"] in seen
        assert not any(
            argv[:4] == ["npu-smi", "info", "-t", "board"] and argv[5] in {"6", "7"}
            for argv in seen
        )

        seen.clear()
        multi_pkg = inspect_environment(
            ".",
            None,
            "ascend",
            device_ids=("0", "2"),
            device_model="910_9391",
            python="py-ascend",
            command=command,
            snapshot=lambda _: {"available": True},
        )
        assert multi_pkg["ascend"]["firmware_version"] == "7.7.0.1.231"
        assert ["npu-smi", "info", "-t", "board", "-i", "0"] in seen
        assert ["npu-smi", "info", "-t", "board", "-i", "1"] in seen

        state["board"]["1"] = (0, "\tFirmware Version : 7.7.0.1.230\n")
        hetero = inspect_environment(
            ".",
            None,
            "ascend",
            device_ids=("0", "2"),
            device_model="910_9391",
            python="py-ascend",
            command=command,
            snapshot=lambda _: {"available": True},
        )
        assert hetero["ascend"]["firmware_version"] is None

        state["board"]["1"] = (0, "\tFirmware Version : NA\n")
        missing_fw = inspect_environment(
            ".",
            None,
            "ascend",
            device_ids=("0", "2"),
            device_model="910_9391",
            python="py-ascend",
            command=command,
            snapshot=lambda _: {"available": True},
        )
        assert missing_fw["ascend"]["firmware_version"] is None

        seen.clear()
        state["upgrade"]["1"] = (0, "\tStatus : OK\n\tVersion : 7.7.0.1.231\n")
        fallback_ok = inspect_environment(
            ".",
            None,
            "ascend",
            device_ids=("0", "2"),
            device_model="910_9391",
            python="py-ascend",
            command=command,
            snapshot=lambda _: {"available": True},
        )
        assert fallback_ok["ascend"]["firmware_version"] == "7.7.0.1.231"
        assert ["npu-smi", "upgrade", "-b", "firmware", "-i", "1"] in seen

        seen.clear()
        state["board"]["1"] = (
            0,
            "\tFirmware Version : 7.7.0.1.231\n\tFirmware Version : 7.7.0.1.230\n",
        )
        intra_pkg_hetero = inspect_environment(
            ".",
            None,
            "ascend",
            device_ids=("2",),
            device_model="910_9391",
            python="py-ascend",
            command=command,
            snapshot=lambda _: {"available": True},
        )
        assert intra_pkg_hetero["ascend"]["firmware_version"] is None
        assert ["npu-smi", "upgrade", "-b", "firmware", "-i", "1"] not in seen

        state["board"]["1"] = (0, "\tFirmware Version : 7.7.0.1.231\n")
        state["cann_stdout"] = "UserWarning: init\n" + json.dumps({"cann_version": "8.0.RC3"})
        noisy_cann = inspect_environment(
            ".",
            None,
            "ascend",
            device_ids=("0",),
            device_model="910_9391",
            python="py-ascend",
            command=command,
            snapshot=lambda _: {"available": True},
        )
        assert noisy_cann["ascend"]["cann_version"] == "8.0.RC3"

        state["cann_stdout"] = json.dumps({"cann_version": None})
        no_cann = inspect_environment(
            ".",
            None,
            "ascend",
            device_ids=("0",),
            device_model="910_9391",
            python="py-ascend",
            command=command,
            snapshot=lambda _: {"available": True},
        )
        assert no_cann["ascend"]["cann_version"] is None

        seen.clear()
        absent_id = inspect_environment(
            ".",
            None,
            "ascend",
            device_ids=("9",),
            device_model="910_9391",
            python="py-ascend",
            command=command,
            snapshot=lambda _: {"available": True},
        )
        assert absent_id["ascend"]["firmware_version"] is None
        assert not any(argv[:4] == ["npu-smi", "info", "-t", "board"] for argv in seen)


def test_cann_probe_snippet_executes_cleanly_without_torch_npu():
    assert _probe_cann_version(sys.executable, probe_command) is None
