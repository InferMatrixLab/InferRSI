"""CPU contracts for Ascend topology island derivation and parallel-round preparation."""

import copy
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from inferrsi.apps.host.platforms import (
    _HIGH_SPEED_TOPO_LINKS,
    derive_topology_device_groups,
)
from inferrsi.apps.host.platforms.ascend import _parse_npu_smi_topo
from inferrsi.apps.workflows.parallel_round import close_round, prepare_round, serve_ticket
from inferrsi.harness.executor.confinement import FixtureBackend
from inferrsi.harness.executor.device_lease import DeviceLease
from inferrsi.harness.manager import prepare_parallel_round, submit_parallel_ticket
from tests.apps.test_ascend_qualification import A2_910B4_CAPTURE, A3_DUAL_CHIP_CAPTURE
from tests.apps.test_ascend_topology import (
    A2_INFO_STDOUT,
    A2_TOPO_STDOUT,
    A3_INFO_STDOUT,
    A3_TOPO_STDOUT,
    _make_command,
)

WHEN = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
DEADLINE = "2026-12-09T13:00:00+00:00"
_REAL_SUBPROCESS_RUN = subprocess.run


def _clock() -> datetime:
    return WHEN


def _patch_npu_smi(stdout: str):
    def _run(argv, *args, **kwargs):
        if argv and argv[0] == "npu-smi":
            return subprocess.CompletedProcess(argv, 0, stdout, "")
        return _REAL_SUBPROCESS_RUN(argv, *args, **kwargs)

    return patch("inferrsi.apps.host.platforms.ascend.subprocess.run", side_effect=_run)


def _dual_island_8_topo() -> dict:
    devices = [str(idx) for idx in range(8)]
    matrix: dict[str, dict[str, str]] = {}
    for src in devices:
        row: dict[str, str] = {}
        for dst in devices:
            if src == dst:
                row[dst] = "X"
            elif (int(src) < 4 and int(dst) < 4) or (int(src) >= 4 and int(dst) >= 4):
                row[dst] = "HCCS"
            else:
                row[dst] = "SYS"
        matrix[src] = row
    return {"status": "observed", "devices": devices, "matrix": matrix}


def _sio_pairs_topo() -> dict:
    return {
        "status": "observed",
        "devices": ["0", "1", "2", "3"],
        "matrix": {
            "0": {"0": "X", "1": "SIO", "2": "SYS", "3": "SYS"},
            "1": {"0": "SIO", "1": "X", "2": "SYS", "3": "SYS"},
            "2": {"0": "SYS", "1": "SYS", "2": "X", "3": "SIO"},
            "3": {"0": "SYS", "1": "SYS", "2": "SIO", "3": "X"},
        },
    }


SINGLE_CHIP_A3_INFO_STDOUT = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.2.0                               Version: 25.2.0                                   |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910_9391            | OK            | 180.0       42                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           0    / 0          3000 / 65536         |
| 1     910_9391            | OK            | 181.0       43                0    / 0             |
| 0                         | 0000:81:00.0  | 0           0    / 0          3000 / 65536         |
| 2     910_9391            | OK            | 179.0       41                0    / 0             |
| 0                         | 0000:41:00.0  | 0           0    / 0          3000 / 65536         |
| 3     910_9391            | OK            | 182.0       44                0    / 0             |
| 0                         | 0000:01:00.0  | 0           0    / 0          3000 / 65536         |
+===========================+===============+====================================================+
"""

REMAPPED_SINGLE_CHIP_INFO_STDOUT = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.2.0                               Version: 25.2.0                                   |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B4-1             | OK            | 90.0        38                0    / 0             |
| 0     1                   | 0000:C1:00.0  | 0           0    / 0          1000 / 65536         |
| 1     910B4-1             | OK            | 91.0        39                0    / 0             |
| 0     0                   | 0000:C2:00.0  | 0           0    / 0          1000 / 65536         |
+===========================+===============+====================================================+
"""

TWO_NPU_HCCS_TOPO_STDOUT = """\
        NPU0       NPU1
NPU0    X          HCCS
NPU1    HCCS       X
"""


def _sum_tree(root: Path, a: str, b: str, *, allowed_visible: set[str] | None = None) -> None:
    allowed = allowed_visible or {"6,7"}
    knobs = root / "knobs"
    knobs.mkdir(parents=True, exist_ok=True)
    (knobs / "a.txt").write_text(a, encoding="utf-8")
    (knobs / "b.txt").write_text(b, encoding="utf-8")
    (root / "eval.py").write_text(
        "import json, os, pathlib, sys\n"
        f"assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES') in {sorted(allowed)!r}\n"
        "a = float(pathlib.Path('knobs/a.txt').read_text())\n"
        "b = float(pathlib.Path('knobs/b.txt').read_text())\n"
        "body = {'metrics': {'latency_ms': a + b}, 'synthetic': True}\n"
        "pathlib.Path(sys.argv[1]).write_text(json.dumps(body))\n",
        encoding="utf-8",
    )


def _ascend_spec(**overrides) -> dict:
    device_count = overrides.pop("device_count", 2)
    spec = {
        "round_id": "r-ascend-topo-01",
        "incumbent_id": "inc-01",
        "backend": "ascend",
        "device_ids": ["0", "6", "7"],
        "device_model": "910B4-1",
        "env": {"ASCEND_RT_VISIBLE_DEVICES": "{device}"},
        "metric": {"name": "latency_ms", "better": "lower"},
        "build": [sys.executable, "-c", "open('build-stamp', 'w').write('ok')"],
        "trial": [sys.executable, "eval.py", "{result}"],
        "validation": [
            sys.executable,
            "-c",
            "import os; assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES') == '6,7'",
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
                "device_count": device_count,
            }
        ],
    }
    spec.update(overrides)
    return spec


def test_derive_topology_device_groups_islands_across_a2_a3_sio_and_8_npu():
    assert _HIGH_SPEED_TOPO_LINKS == frozenset({"HCCS", "HCCS_SW", "SIO"})

    a2_parsed = _parse_npu_smi_topo(A2_TOPO_STDOUT, discovered_ids=("0", "6", "7"))
    assert derive_topology_device_groups(a2_parsed, device_ids=("0", "6", "7")) == [
        ["0"],
        ["6", "7"],
    ]

    a3_parsed = _parse_npu_smi_topo(A3_TOPO_STDOUT, discovered_ids=("0", "1", "2", "3"))
    assert derive_topology_device_groups(a3_parsed, device_ids=("0", "1", "2", "3")) == [
        ["0", "1"],
        ["2", "3"],
    ]

    dual_8 = _dual_island_8_topo()
    assert derive_topology_device_groups(dual_8, device_ids=[str(i) for i in range(8)]) == [
        ["0", "1", "2", "3"],
        ["4", "5", "6", "7"],
    ]

    assert derive_topology_device_groups(
        _sio_pairs_topo(), device_ids=("0", "1", "2", "3")
    ) == [["0", "1"], ["2", "3"]]


def test_derive_topology_device_groups_preserves_caller_order_and_subsets():
    a2_parsed = _parse_npu_smi_topo(A2_TOPO_STDOUT, discovered_ids=("0", "6", "7"))
    assert derive_topology_device_groups(a2_parsed, device_ids=("7", "0", "6")) == [
        ["7", "6"],
        ["0"],
    ]
    assert derive_topology_device_groups(a2_parsed, device_ids=("6",)) == [["6"]]

    dual_8 = _dual_island_8_topo()
    derived = derive_topology_device_groups(dual_8, device_ids=("5", "2", "4", "0"))
    assert derived == [["5", "4"], ["2", "0"]]
    derived[0].append("mutated")
    assert dual_8["devices"] == [str(i) for i in range(8)]


@pytest.mark.parametrize(
    "bad_link_tiers",
    [
        (),
        [],
        "HCCS",
        b"HCCS",
        {"HCCS"},
        None,
        ("HCCS", "HCCS"),
        ("HCCS", 1),
        ("HCCS", ["SIO"]),
        ("SYS",),
        ("PHB",),
        ("PXB",),
        ("PIX",),
        ("NODE",),
        ("NA",),
        ("X",),
        ("hccs",),
        ("",),
        ("HCCS", "SYS"),
    ],
)
def test_derive_topology_device_groups_rejects_invalid_or_slow_link_tiers(bad_link_tiers):
    a2_parsed = _parse_npu_smi_topo(A2_TOPO_STDOUT, discovered_ids=("0", "6", "7"))
    with pytest.raises(ValueError):
        derive_topology_device_groups(
            a2_parsed,
            device_ids=("0", "6", "7"),
            link_tiers=bad_link_tiers,
        )


@pytest.mark.parametrize(
    "bad_device_ids",
    [
        (),
        [],
        "06",
        b"06",
        {"0", "6"},
        None,
        ["0", ""],
        ["0", "  "],
        ["0", 6],
        ["0", ["6"]],
        ["0", "6", "0"],
        ["0", "9"],
    ],
)
def test_derive_topology_device_groups_rejects_invalid_or_missing_device_ids(bad_device_ids):
    a2_parsed = _parse_npu_smi_topo(A2_TOPO_STDOUT, discovered_ids=("0", "6", "7"))
    with pytest.raises(ValueError):
        derive_topology_device_groups(a2_parsed, device_ids=bad_device_ids)


def test_derive_topology_device_groups_rejects_non_clique_components():
    a3_parsed = _parse_npu_smi_topo(A3_TOPO_STDOUT, discovered_ids=("0", "1", "2", "3"))
    with pytest.raises(ValueError, match="Non-clique"):
        derive_topology_device_groups(
            a3_parsed,
            device_ids=("0", "1", "2", "3"),
            link_tiers=("HCCS", "HCCS_SW"),
        )

    assert derive_topology_device_groups(
        a3_parsed,
        device_ids=("0", "1"),
        link_tiers=("HCCS", "HCCS_SW"),
    ) == [["0", "1"]]

    path_topo = {
        "status": "observed",
        "devices": ["0", "1", "2"],
        "matrix": {
            "0": {"0": "X", "1": "HCCS", "2": "PHB"},
            "1": {"0": "HCCS", "1": "X", "2": "HCCS"},
            "2": {"0": "PHB", "1": "HCCS", "2": "X"},
        },
    }
    with pytest.raises(ValueError, match="Non-clique"):
        derive_topology_device_groups(path_topo, device_ids=("0", "1", "2"))


@pytest.mark.parametrize(
    "bad_topology",
    [
        None,
        "observed",
        [],
        {"status": "unobserved", "reason": "npu-smi topo failed"},
        {"status": "observed", "devices": [], "matrix": {}},
        {"status": "observed", "devices": "06", "matrix": {}},
        {"status": "observed", "devices": ["0", "0"], "matrix": {"0": {"0": "X"}}},
        {"status": "observed", "devices": ["0", 6], "matrix": {}},
        {"status": "observed", "devices": ["0", "6"], "matrix": None},
        {
            "status": "observed",
            "devices": ["0", "6"],
            "matrix": {"0": {"0": "X", "6": "HCCS"}},
        },
        {
            "status": "observed",
            "devices": ["0", "6"],
            "matrix": {
                "0": {"0": "X", "6": "HCCS"},
                "6": {"0": "HCCS"},
            },
        },
        {
            "status": "observed",
            "devices": ["0", "6"],
            "matrix": {
                "0": {"0": "X", "6": "HCCS"},
                "6": {"0": "SYS", "6": "X"},
            },
        },
        {
            "status": "observed",
            "devices": ["0", "6"],
            "matrix": {
                "0": {"0": "HCCS", "6": "HCCS"},
                "6": {"0": "HCCS", "6": "X"},
            },
        },
        {
            "status": "observed",
            "devices": ["0", "6"],
            "matrix": {
                "0": {"0": "X", "6": "X"},
                "6": {"0": "X", "6": "X"},
            },
        },
        {
            "status": "observed",
            "devices": ["0", "6"],
            "matrix": {
                "0": {"0": "X", "6": "HCS"},
                "6": {"0": "HCS", "6": "X"},
            },
        },
        {
            "status": "observed",
            "devices": ["0", "6"],
            "matrix": {
                "0": {"0": "X", "6": None},
                "6": {"0": None, "6": "X"},
            },
        },
    ],
)
def test_derive_topology_device_groups_rejects_unobserved_or_malformed_topology(bad_topology):
    with pytest.raises(ValueError):
        derive_topology_device_groups(bad_topology, device_ids=("0", "6"))


def test_prepare_round_off_mode_is_byte_identical_to_prepare_parallel_round(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10", allowed_visible={"6", "7", "6,7"})
    base_spec = _ascend_spec(
        backend="cuda",
        device_model="L20X",
        device_ids=["0", "1"],
        device_count=1,
        env={"CUDA_VISIBLE_DEVICES": "{device}"},
    )
    seen: list[list[str]] = []

    def _never_called(argv: list[str]) -> dict:
        seen.append(list(argv))
        raise AssertionError("topology_mode='off' must not invoke command")

    legacy_dir = tmp_path / "legacy"
    off_dir = tmp_path / "off"
    legacy_plan = prepare_parallel_round(base_spec, incumbent, legacy_dir)
    off_plan = prepare_round(base_spec, incumbent, off_dir, command=_never_called)

    assert seen == []
    assert off_plan["round_digest"] == legacy_plan["round_digest"]
    assert (off_dir / "round-plan.json").read_bytes() == (
        legacy_dir / "round-plan.json"
    ).read_bytes()

    groups = [["0"], ["1"]]
    legacy_grouped = tmp_path / "legacy-grouped"
    off_grouped = tmp_path / "off-grouped"
    plan_a = prepare_parallel_round(base_spec, incumbent, legacy_grouped, device_groups=groups)
    plan_b = prepare_round(
        base_spec,
        incumbent,
        off_grouped,
        device_groups=groups,
        topology_mode="off",
        command=_never_called,
    )
    assert plan_b["round_digest"] == plan_a["round_digest"]
    assert (off_grouped / "round-plan.json").read_bytes() == (
        legacy_grouped / "round-plan.json"
    ).read_bytes()


def test_prepare_round_ascend_hccs_end_to_end_serve_and_close(tmp_path, monkeypatch):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10", allowed_visible={"6,7"})
    round_dir = tmp_path / "round"
    spec = _ascend_spec()
    original_spec = copy.deepcopy(spec)
    seen: list[list[str]] = []

    plan = prepare_round(
        spec,
        incumbent,
        round_dir,
        topology_mode="ascend_hccs",
        command=_make_command(A2_910B4_CAPTURE, A2_TOPO_STDOUT, seen=seen),
    )

    assert seen == [["npu-smi", "info"], ["npu-smi", "info", "-t", "topo"]]
    assert spec == original_spec
    assert plan["device_groups"] == [["0"], ["6", "7"]]

    work = tmp_path / "work"
    _sum_tree(work, "8", "10", allowed_visible={"6,7"})
    ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    with _patch_npu_smi(A2_910B4_CAPTURE):
        with DeviceLease(round_dir / "leases").acquire("6"):
            queued = serve_ticket(
                round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
            )
            assert queued == {"ticket": ticket, "status": "queued"}
            DeviceLease(round_dir / "leases").acquire("0").release()
            DeviceLease(round_dir / "leases").acquire("7").release()

        measured = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
        assert measured["status"] == "measured"
        assert measured["verdict"] == "PASS"
        assert measured["devices"] == ["6", "7"]

        closed = close_round(
            round_dir, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
        assert closed["status"] == "closed"
        assert closed["accepted"] is True


def test_prepare_round_ascend_hccs_explicit_device_groups_match_and_conflict(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    cmd = _make_command(A2_INFO_STDOUT, A2_TOPO_STDOUT)

    derived_dir = tmp_path / "derived"
    matching_arg_dir = tmp_path / "matching-arg"
    matching_spec_dir = tmp_path / "matching-spec"

    plan_derived = prepare_round(
        _ascend_spec(), incumbent, derived_dir, topology_mode="ascend_hccs", command=cmd
    )
    plan_arg = prepare_round(
        _ascend_spec(),
        incumbent,
        matching_arg_dir,
        device_groups=[["0"], ["6", "7"]],
        topology_mode="ascend_hccs",
        command=cmd,
    )
    plan_spec = prepare_round(
        _ascend_spec(device_groups=[["0"], ["6", "7"]]),
        incumbent,
        matching_spec_dir,
        topology_mode="ascend_hccs",
        command=cmd,
    )
    expected_bytes = (derived_dir / "round-plan.json").read_bytes()
    assert plan_arg["round_digest"] == plan_derived["round_digest"]
    assert plan_spec["round_digest"] == plan_derived["round_digest"]
    assert (matching_arg_dir / "round-plan.json").read_bytes() == expected_bytes
    assert (matching_spec_dir / "round-plan.json").read_bytes() == expected_bytes

    for idx, bad_groups in enumerate(
        [
            [["0", "6"], ["7"]],
            [["6", "7"], ["0"]],
            [["0"], ["7", "6"]],
            [["0", "6", "7"]],
            [["0"], ["6"]],
        ]
    ):
        arg_conflict = tmp_path / f"arg-conflict-{idx}"
        with pytest.raises(ValueError):
            prepare_round(
                _ascend_spec(),
                incumbent,
                arg_conflict,
                device_groups=bad_groups,
                topology_mode="ascend_hccs",
                command=cmd,
            )
        assert not (arg_conflict / "round-plan.json").exists()

        spec_conflict = tmp_path / f"spec-conflict-{idx}"
        with pytest.raises(ValueError):
            prepare_round(
                _ascend_spec(device_groups=bad_groups),
                incumbent,
                spec_conflict,
                topology_mode="ascend_hccs",
                command=cmd,
            )
        assert not (spec_conflict / "round-plan.json").exists()

    null_spec_dir = tmp_path / "null-spec-groups"
    with pytest.raises(ValueError):
        prepare_round(
            _ascend_spec(device_groups=None),
            incumbent,
            null_spec_dir,
            topology_mode="ascend_hccs",
            command=cmd,
        )
    assert not (null_spec_dir / "round-plan.json").exists()


@pytest.mark.parametrize("bad_mode", ["on", "auto", "cuda", "", None, 123, True])
def test_prepare_round_rejects_invalid_topology_mode(tmp_path, bad_mode):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    seen: list[list[str]] = []

    with pytest.raises(ValueError, match="Unsupported topology_mode"):
        prepare_round(
            _ascend_spec(),
            incumbent,
            round_dir,
            topology_mode=bad_mode,
            command=_make_command(A2_INFO_STDOUT, A2_TOPO_STDOUT, seen=seen),
        )
    assert seen == []
    assert not (round_dir / "round-plan.json").exists()


@pytest.mark.parametrize(
    ("spec_value", "link_tiers"),
    [
        ("not-a-dict", ("HCCS", "SIO")),
        (_ascend_spec(backend="cuda"), ("HCCS", "SIO")),
        (_ascend_spec(backend=None), ("HCCS", "SIO")),
        (_ascend_spec(device_model=""), ("HCCS", "SIO")),
        (_ascend_spec(device_model=None), ("HCCS", "SIO")),
        (_ascend_spec(device_ids=[]), ("HCCS", "SIO")),
        (_ascend_spec(device_ids=["6", "6"]), ("HCCS", "SIO")),
        (_ascend_spec(device_ids="6,7"), ("HCCS", "SIO")),
        (_ascend_spec(env={}), ("HCCS", "SIO")),
        (_ascend_spec(env=None), ("HCCS", "SIO")),
        (_ascend_spec(env={"ASCEND_RT_VISIBLE_DEVICES": "6,7"}), ("HCCS", "SIO")),
        (_ascend_spec(env={"ASCEND_VISIBLE_DEVICES": "{device}"}), ("HCCS", "SIO")),
        (_ascend_spec(), ("SYS",)),
    ],
)
def test_prepare_round_ascend_hccs_rejects_invalid_spec_before_probing(
    tmp_path, spec_value, link_tiers
):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")
    round_dir = tmp_path / "round"
    seen: list[list[str]] = []

    with pytest.raises(ValueError):
        prepare_round(
            spec_value,
            incumbent,
            round_dir,
            topology_mode="ascend_hccs",
            link_tiers=link_tiers,
            command=_make_command(A2_INFO_STDOUT, A2_TOPO_STDOUT, seen=seen),
        )
    assert seen == []
    assert not (round_dir / "round-plan.json").exists()


def test_prepare_round_ascend_hccs_fails_closed_on_probe_topo_and_dual_chip_mismatch(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10")

    cases = [
        (
            "info-failed",
            _ascend_spec(),
            ("HCCS", "SIO"),
            _make_command("", A2_TOPO_STDOUT, info_returncode=1),
        ),
        (
            "model-mismatch",
            _ascend_spec(device_model="910B3"),
            ("HCCS", "SIO"),
            _make_command(A2_INFO_STDOUT, A2_TOPO_STDOUT),
        ),
        (
            "topo-failed",
            _ascend_spec(),
            ("HCCS", "SIO"),
            _make_command(A2_INFO_STDOUT, "", topo_returncode=1),
        ),
        (
            "topo-malformed",
            _ascend_spec(),
            ("HCCS", "SIO"),
            _make_command(A2_INFO_STDOUT, A2_INFO_STDOUT),
        ),
        (
            "a3-dual-chip-phy-id-vs-npu-id",
            _ascend_spec(device_model="910_9391", device_ids=["0", "1", "2", "3"]),
            ("HCCS", "SIO"),
            _make_command(A3_INFO_STDOUT, A3_TOPO_STDOUT),
        ),
        (
            "a3-dual-chip-high-phy-ids",
            _ascend_spec(device_model="910_9391", device_ids=["4", "5"]),
            ("HCCS", "SIO"),
            _make_command(A3_INFO_STDOUT, A3_TOPO_STDOUT),
        ),
        (
            "a3-dual-chip-two-npu-capture",
            _ascend_spec(device_model="910_9391", device_ids=["0", "1"]),
            ("HCCS", "SIO"),
            _make_command(A3_DUAL_CHIP_CAPTURE, TWO_NPU_HCCS_TOPO_STDOUT),
        ),
        (
            "remapped-single-chip-phy-id",
            _ascend_spec(device_model="910B4-1", device_ids=["0", "1"]),
            ("HCCS", "SIO"),
            _make_command(REMAPPED_SINGLE_CHIP_INFO_STDOUT, TWO_NPU_HCCS_TOPO_STDOUT),
        ),
        (
            "single-chip-a3-non-clique-hccs-sw",
            _ascend_spec(device_model="910_9391", device_ids=["0", "1", "2", "3"]),
            ("HCCS", "HCCS_SW"),
            _make_command(SINGLE_CHIP_A3_INFO_STDOUT, A3_TOPO_STDOUT),
        ),
        (
            "lane-device-count-exceeds-largest-derived-island",
            _ascend_spec(device_count=3),
            ("HCCS", "SIO"),
            _make_command(A2_INFO_STDOUT, A2_TOPO_STDOUT),
        ),
    ]

    for name, spec, link_tiers, cmd in cases:
        round_dir = tmp_path / name
        with pytest.raises(ValueError):
            prepare_round(
                spec,
                incumbent,
                round_dir,
                topology_mode="ascend_hccs",
                link_tiers=link_tiers,
                command=cmd,
            )
        assert not (round_dir / "round-plan.json").exists(), name

    single_chip_ok_dir = tmp_path / "single-chip-a3-ok"
    plan = prepare_round(
        _ascend_spec(device_model="910_9391", device_ids=["0", "1", "2", "3"]),
        incumbent,
        single_chip_ok_dir,
        topology_mode="ascend_hccs",
        command=_make_command(SINGLE_CHIP_A3_INFO_STDOUT, A3_TOPO_STDOUT),
    )
    assert plan["device_groups"] == [["0", "1"], ["2", "3"]]
