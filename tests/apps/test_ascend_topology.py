"""CPU contracts for read-only Ascend ``npu-smi info -t topo`` discovery."""

import pytest

from inferrsi.apps.host.platforms import inspect_ascend, inspect_device
from inferrsi.apps.host.platforms.ascend import _parse_npu_smi_topo

# Sanitized Atlas 800I A2 (910B4-1) npu-smi info layout (NPU 0, 6, 7).
A2_INFO_STDOUT = """\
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

# Sanitized Atlas 800I A2 (910B4-1) npu-smi info -t topo layout (NPU 0, 6, 7).
A2_TOPO_STDOUT = """\
        NPU0       NPU6       NPU7
NPU0    X          SYS        SYS
NPU6    SYS        X          HCCS
NPU7    SYS        HCCS       X

Legend:

  X    = Self
  SYS  = Path traversing PCIe and NUMA nodes
  PHB  = Path traversing PCIe and a PCIe Host Bridge
  HCCS = Connection traversing HCCS
  NA   = Unknown relationship
"""

A2_TOPO_WITH_CPU_AFFINITY_STDOUT = """\
        NPU0       NPU6       NPU7       CPU Affinity
NPU0    X          SYS        SYS        0-23
NPU6    SYS        X          HCCS       24-47
NPU7    SYS        HCCS       X          24-47

Legend:

  X    = Self
  SYS  = Path traversing PCIe and NUMA nodes
  HCCS = Connection traversing HCCS
"""

# Sanitized Atlas A3 (910_9391) npu-smi info layout (NPU 0..3).
A3_INFO_STDOUT = """\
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

# Sanitized Atlas A3 (910_9391) npu-smi info -t topo layout with HCCS, HCCS_SW, and SYS.
A3_TOPO_STDOUT = """\
        NPU0       NPU1       NPU2       NPU3
NPU0    X          HCCS       HCCS_SW    SYS
NPU1    HCCS       X          SYS        HCCS_SW
NPU2    HCCS_SW    SYS        X          HCCS
NPU3    SYS        HCCS_SW    HCCS       X

Legend:

  X       = Self
  HCCS    = Connection traversing HCCS
  HCCS_SW = Connection traversing HCCS switch
  SYS     = Path traversing PCIe and NUMA nodes
"""


def _make_command(
    info_stdout: str,
    topo_stdout: str = "",
    *,
    info_returncode: int | None = 0,
    topo_returncode: int | None = 0,
    topo_stderr: str = "",
    seen: list[list[str]] | None = None,
):
    def _command(argv: list[str]) -> dict:
        if seen is not None:
            seen.append(list(argv))
        if argv == ["npu-smi", "info"]:
            return {
                "argv": argv,
                "returncode": info_returncode,
                "stdout": info_stdout,
                "stderr": "" if info_returncode == 0 else "npu-smi info failed",
            }
        if argv == ["npu-smi", "info", "-t", "topo"]:
            return {
                "argv": argv,
                "returncode": topo_returncode,
                "stdout": topo_stdout,
                "stderr": topo_stderr,
            }
        raise AssertionError(f"Unexpected command invocation: {argv!r}")

    return _command


@pytest.mark.parametrize("topo_stdout", [A2_TOPO_STDOUT, A2_TOPO_WITH_CPU_AFFINITY_STDOUT])
def test_a2_910b4_observed_topology_and_raw_probe(topo_stdout):
    seen: list[list[str]] = []
    device = inspect_device(
        "ascend",
        device_ids=("6", "7"),
        device_model="910B4-1",
        command=_make_command(A2_INFO_STDOUT, topo_stdout, seen=seen),
    )

    assert seen == [["npu-smi", "info"], ["npu-smi", "info", "-t", "topo"]]
    assert device["status"] == "available"
    assert device["selection_verified"] is True
    assert device["devices"] == [
        {"id": "0", "name": "910B4-1"},
        {"id": "6", "name": "910B4-1"},
        {"id": "7", "name": "910B4-1"},
    ]
    assert device["topology"] == {
        "argv": ["npu-smi", "info", "-t", "topo"],
        "returncode": 0,
        "stdout": topo_stdout,
        "stderr": "",
    }
    assert device["topology_parsed"] == {
        "status": "observed",
        "devices": ["0", "6", "7"],
        "matrix": {
            "0": {"0": "X", "6": "SYS", "7": "SYS"},
            "6": {"0": "SYS", "6": "X", "7": "HCCS"},
            "7": {"0": "SYS", "6": "HCCS", "7": "X"},
        },
    }


def test_a3_910_9391_observed_topology_with_hccs_switch_links():
    device = inspect_ascend(
        device_ids=("0", "1"),
        device_model="910_9391",
        command=_make_command(A3_INFO_STDOUT, A3_TOPO_STDOUT),
    )

    assert device["status"] == "available"
    assert device["selection_verified"] is True
    assert device["topology"]["returncode"] == 0
    assert device["topology_parsed"] == {
        "status": "observed",
        "devices": ["0", "1", "2", "3"],
        "matrix": {
            "0": {"0": "X", "1": "HCCS", "2": "HCCS_SW", "3": "SYS"},
            "1": {"0": "HCCS", "1": "X", "2": "SYS", "3": "HCCS_SW"},
            "2": {"0": "HCCS_SW", "1": "SYS", "2": "X", "3": "HCCS"},
            "3": {"0": "SYS", "1": "HCCS_SW", "2": "HCCS", "3": "X"},
        },
    }


@pytest.mark.parametrize(
    ("name", "bad_topo"),
    [
        (
            "unknown_npu_id",
            "        NPU0    NPU6    NPU9\n"
            "NPU0    X       SYS     SYS\n"
            "NPU6    SYS     X       HCCS\n"
            "NPU9    SYS     HCCS    X\n",
        ),
        (
            "mismatched_row_col_headers",
            "        NPU0    NPU6    NPU7\n"
            "NPU0    X       SYS     SYS\n"
            "NPU7    SYS     HCCS    X\n"
            "NPU6    SYS     X       HCCS\n",
        ),
        (
            "missing_row_non_square",
            "        NPU0    NPU6    NPU7\n"
            "NPU0    X       SYS     SYS\n"
            "NPU6    SYS     X       HCCS\n",
        ),
        (
            "extra_cell_non_square",
            "        NPU0    NPU6\n"
            "NPU0    X       SYS     HCCS\n"
            "NPU6    SYS     X       HCCS\n",
        ),
        (
            "duplicate_header_id",
            "        NPU0    NPU0\n"
            "NPU0    X       HCCS\n"
            "NPU0    HCCS    X\n",
        ),
        (
            "asymmetric_links",
            "        NPU0    NPU6\n"
            "NPU0    X       SYS\n"
            "NPU6    HCCS    X\n",
        ),
        (
            "non_self_diagonal",
            "        NPU0    NPU6\n"
            "NPU0    HCCS    SYS\n"
            "NPU6    SYS     HCCS\n",
        ),
        (
            "off_diagonal_self_marker",
            "        NPU0    NPU6\n"
            "NPU0    X       X\n"
            "NPU6    X       X\n",
        ),
        (
            "omitted_discovered_device_symmetric_submatrix",
            "        NPU0    NPU6\n"
            "NPU0    X       SYS\n"
            "NPU6    SYS     X\n",
        ),
        (
            "unrecognized_link_token_typo",
            "        NPU0    NPU6    NPU7\n"
            "NPU0    X       HCS     SYS\n"
            "NPU6    HCS     X       HCCS\n"
            "NPU7    SYS     HCCS    X\n",
        ),
        ("empty_output", ""),
        ("npu_smi_info_table_instead_of_topo", A2_INFO_STDOUT),
    ],
)
def test_mismatched_or_malformed_topology_is_unobserved_without_affecting_discovery(name, bad_topo):
    device = inspect_ascend(
        device_ids=("6", "7"),
        device_model="910B4-1",
        command=_make_command(A2_INFO_STDOUT, bad_topo),
    )

    assert device["status"] == "available", name
    assert device["selection_verified"] is True, name
    assert [item["id"] for item in device["devices"]] == ["0", "6", "7"], name
    assert device["topology"]["stdout"] == bad_topo
    parsed = device["topology_parsed"]
    assert parsed["status"] == "unobserved", name
    assert parsed.get("reason"), name
    assert "matrix" not in parsed
    assert "devices" not in parsed


@pytest.mark.parametrize("returncode", [1, None])
def test_topo_command_failure_is_unobserved_without_affecting_discovery(returncode):
    device = inspect_ascend(
        device_ids=("6", "7"),
        device_model="910B4-1",
        command=_make_command(
            A2_INFO_STDOUT,
            "",
            topo_returncode=returncode,
            topo_stderr="npu-smi topo unsupported",
        ),
    )

    assert device["status"] == "available"
    assert device["selection_verified"] is True
    assert [item["id"] for item in device["devices"]] == ["0", "6", "7"]
    assert device["topology"] == {
        "argv": ["npu-smi", "info", "-t", "topo"],
        "returncode": returncode,
        "stdout": "",
        "stderr": "npu-smi topo unsupported",
    }
    assert device["topology_parsed"] == {
        "status": "unobserved",
        "reason": "npu-smi info -t topo command unavailable or failed",
    }


def test_primary_npu_smi_info_failure_skips_topology_probe():
    seen: list[list[str]] = []
    device = inspect_ascend(
        device_ids=("0",),
        device_model="910B4-1",
        command=_make_command("", A2_TOPO_STDOUT, info_returncode=1, seen=seen),
    )

    assert seen == [["npu-smi", "info"]]
    assert device["status"] == "unavailable"
    assert device["selection_verified"] is False
    assert "topology" not in device
    assert "topology_parsed" not in device


def test_parse_npu_smi_topo_rejects_empty_or_duplicate_discovered_ids():
    empty = _parse_npu_smi_topo(A2_TOPO_STDOUT, discovered_ids=())
    assert empty["status"] == "unobserved"
    assert empty["reason"]

    duplicate = _parse_npu_smi_topo(A2_TOPO_STDOUT, discovered_ids=("0", "6", "6"))
    assert duplicate["status"] == "unobserved"
    assert duplicate["reason"]
