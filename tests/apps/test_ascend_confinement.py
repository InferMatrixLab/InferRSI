"""CPU contracts for Ascend physical device-view confinement builder and plan validation."""

import ast
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from inferrsi.apps.host.platforms import (
    PLATFORM_CONFINEMENT_VIEWS,
    PLATFORM_PROBES,
    PLATFORM_QUALIFIERS,
    ConfinementViewProvider,
    build_ascend_confinement_view,
    get_platform_confinement_view,
    validate_ascend_confinement_plan,
)
from inferrsi.apps.host.platforms.ascend import (
    build_confinement_view,
    validate_confinement_plan,
)
from inferrsi.apps.workflows.parallel_round import close_round, prepare_round, serve_ticket
from inferrsi.harness.executor.confinement import FixtureBackend
from inferrsi.harness.manager import (
    _parallel_round as parallel_round_manager,
)
from inferrsi.harness.manager import (
    prepare_parallel_round,
    submit_parallel_ticket,
)
from tests.apps.test_ascend_qualification import A2_910B4_CAPTURE
from tests.apps.test_ascend_topology import A2_INFO_STDOUT, A2_TOPO_STDOUT, _make_command

WHEN = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
DEADLINE = "2026-12-14T13:00:00+00:00"
_REAL_SUBPROCESS_RUN = subprocess.run
_REPO = Path(__file__).resolve().parents[2]


def _clock() -> datetime:
    return WHEN


def _patch_npu_smi(stdout: str):
    def _run(argv, *args, **kwargs):
        if argv and argv[0] == "npu-smi":
            return subprocess.CompletedProcess(argv, 0, stdout, "")
        return _REAL_SUBPROCESS_RUN(argv, *args, **kwargs)

    return patch("inferrsi.apps.host.platforms.ascend.subprocess.run", side_effect=_run)


def _sum_tree(root: Path, a: str, b: str, *, env_var: str, allowed: set[str]) -> None:
    knobs = root / "knobs"
    knobs.mkdir(parents=True, exist_ok=True)
    (knobs / "a.txt").write_text(a, encoding="utf-8")
    (knobs / "b.txt").write_text(b, encoding="utf-8")
    (root / "eval.py").write_text(
        "import json, os, pathlib, sys\n"
        f"assert os.environ.get({env_var!r}) in {sorted(allowed)!r}\n"
        "a = float(pathlib.Path('knobs/a.txt').read_text())\n"
        "b = float(pathlib.Path('knobs/b.txt').read_text())\n"
        "body = {'metrics': {'latency_ms': a + b}, 'synthetic': True}\n"
        "pathlib.Path(sys.argv[1]).write_text(json.dumps(body))\n",
        encoding="utf-8",
    )


def _round_spec(**overrides) -> dict:
    spec = {
        "round_id": "r-ascend-conf-01",
        "incumbent_id": "inc-01",
        "backend": "ascend",
        "device_ids": ["6", "7"],
        "device_model": "910B4-1",
        "env": {"ASCEND_RT_VISIBLE_DEVICES": "{device}"},
        "metric": {"name": "latency_ms", "better": "lower"},
        "build": [sys.executable, "-c", "open('build-stamp', 'w').write('ok')"],
        "trial": [sys.executable, "eval.py", "{result}"],
        "validation": [
            sys.executable,
            "-c",
            "import os; assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES') in {'6', '7', '6,7'}",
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


def test_confinement_registry_separation_and_zero_core_imports():
    assert PLATFORM_CONFINEMENT_VIEWS is not PLATFORM_PROBES
    assert PLATFORM_CONFINEMENT_VIEWS is not PLATFORM_QUALIFIERS
    assert set(PLATFORM_CONFINEMENT_VIEWS) == {"ascend"}

    provider = get_platform_confinement_view("ascend")
    assert isinstance(provider, ConfinementViewProvider)
    assert provider.build is build_confinement_view
    assert provider.validate is validate_confinement_plan
    assert build_ascend_confinement_view is build_confinement_view
    assert validate_ascend_confinement_plan is validate_confinement_plan

    builder, validator = provider
    assert builder is build_confinement_view
    assert validator is validate_confinement_plan

    with pytest.raises(ValueError, match="not supported for backend"):
        get_platform_confinement_view("cuda")
    with pytest.raises(ValueError, match="not supported for backend"):
        get_platform_confinement_view("rocm")

    for rel in (
        "src/inferrsi/apps/host/platforms/__init__.py",
        "src/inferrsi/apps/host/platforms/ascend.py",
    ):
        tree = ast.parse((_REPO / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(
                        ("inferrsi.harness", "inferrsi.box", "inferrsi.knowledge")
                    ), (rel, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("inferrsi.harness", "inferrsi.box", "inferrsi.knowledge")
                ), (rel, node.module)


def test_build_confinement_view_910b_and_a3_dual_chip_phy_ids():
    view_910b = build_confinement_view(["0", "1", "2", "3"])
    assert view_910b == {
        "device_paths": {
            "0": ["/dev/davinci0"],
            "1": ["/dev/davinci1"],
            "2": ["/dev/davinci2"],
            "3": ["/dev/davinci3"],
        },
        "shared_device_paths": [
            "/dev/davinci_manager",
            "/dev/devmm_svm",
            "/dev/hisi_hdc",
        ],
        "runtime_paths": [
            "/usr/local/Ascend/driver",
            "/usr/local/Ascend/ascend-toolkit/latest",
            "/usr/local/dcmi",
        ],
    }
    assert all(type(paths) is list for paths in view_910b["device_paths"].values())
    assert type(view_910b["shared_device_paths"]) is list
    assert type(view_910b["runtime_paths"]) is list

    a3_phy_ids = [str(idx) for idx in range(8)]
    view_a3 = build_confinement_view(a3_phy_ids)
    assert view_a3["device_paths"] == {
        phy_id: [f"/dev/davinci{phy_id}"] for phy_id in a3_phy_ids
    }
    validate_confinement_plan(view_a3, device_ids=a3_phy_ids)


def test_build_confinement_view_injectable_dev_root_and_runtime_paths(tmp_path):
    fixture_root = tmp_path / "davinci_fixture"
    dev_root = fixture_root / "dev"
    dev_root.mkdir(parents=True)
    cann_root = fixture_root / "cann"
    cann_version = cann_root / "8.0.0"
    cann_version.mkdir(parents=True)
    cann_latest = cann_root / "latest"
    cann_latest.symlink_to(cann_version)

    view = build_confinement_view(
        ["0", "7"],
        runtime_paths=[cann_latest, "/etc/ascend_install.info"],
        dev_root=dev_root,
    )
    assert view == {
        "device_paths": {
            "0": [f"{dev_root}/davinci0"],
            "7": [f"{dev_root}/davinci7"],
        },
        "shared_device_paths": [
            f"{dev_root}/davinci_manager",
            f"{dev_root}/devmm_svm",
            f"{dev_root}/hisi_hdc",
        ],
        "runtime_paths": [str(cann_latest), "/etc/ascend_install.info"],
    }
    validate_confinement_plan(view, device_ids=["0", "7"], dev_root=dev_root)

    empty_runtime_view = build_confinement_view(["6"], runtime_paths=(), dev_root=dev_root)
    assert empty_runtime_view["runtime_paths"] == []
    validate_confinement_plan(empty_runtime_view, device_ids=["6"], dev_root=dev_root)


@pytest.mark.parametrize(
    "bad_device_ids",
    [
        (),
        [],
        "0",
        b"0",
        {"0"},
        None,
        [True],
        [False],
        [0],
        [1],
        [None],
        [""],
        [" "],
        [" 0"],
        ["0 "],
        ["0\n"],
        ["00"],
        ["01"],
        ["-1"],
        ["+0"],
        ["\u0660"],
        ["\uff10"],
        ["\u00b2"],
        ["davinci0"],
        ["NPU0"],
        ["0,1"],
        ["0", "0"],
        ["0", "01"],
    ],
)
def test_build_and_validate_reject_non_canonical_device_ids(bad_device_ids):
    with pytest.raises(ValueError):
        build_confinement_view(bad_device_ids)

    with pytest.raises(ValueError):
        validate_confinement_plan(
            {
                "device_ids": bad_device_ids,
                "device_paths": {"0": ["/dev/davinci0"]},
                "shared_device_paths": [
                    "/dev/davinci_manager",
                    "/dev/devmm_svm",
                    "/dev/hisi_hdc",
                ],
                "runtime_paths": [],
            }
        )


def test_validate_rejects_sibling_and_device_path_leaks(tmp_path):
    base_shared = ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"]

    bad_device_maps = [
        {"0": ["/dev/davinci0", "/dev/davinci1"], "1": ["/dev/davinci1"]},
        {"0": ["/dev/davinci1"], "1": ["/dev/davinci0"]},
        {"0": [], "1": ["/dev/davinci1"]},
        {"0": ["/dev/davinci0"]},
        {"0": ["/dev/davinci0"], "1": ["/dev/davinci1"], "2": ["/dev/davinci2"]},
        {"0": ["/dev/davinci0"], "01": ["/dev/davinci01"]},
        {"0": ["/dev/davinci0", "/dev/davinci0"], "1": ["/dev/davinci1"]},
        {"0": ["/dev/davinci0", "/dev/hisi_hdc"], "1": ["/dev/davinci1"]},
        {"0": ["/dev/./davinci0"], "1": ["/dev/davinci1"]},
        {"0": ["/dev/davinci0/"], "1": ["/dev/davinci1"]},
        {"0": "/dev/davinci0", "1": ["/dev/davinci1"]},
        {},
        None,
    ]
    for bad_map in bad_device_maps:
        with pytest.raises(ValueError):
            validate_confinement_plan(
                {
                    "device_ids": ["0", "1"],
                    "device_paths": bad_map,
                    "shared_device_paths": list(base_shared),
                    "runtime_paths": [],
                }
            )

    dev_root = tmp_path / "dev"
    dev_root.mkdir()
    (dev_root / "davinci1").write_text("", encoding="utf-8")
    (dev_root / "davinci0").symlink_to(dev_root / "davinci1")
    with pytest.raises(ValueError, match="symlink"):
        validate_confinement_plan(
            {
                "device_ids": ["0"],
                "device_paths": {"0": [str(dev_root / "davinci0")]},
                "shared_device_paths": [
                    str(dev_root / "davinci_manager"),
                    str(dev_root / "devmm_svm"),
                    str(dev_root / "hisi_hdc"),
                ],
                "runtime_paths": [],
            },
            dev_root=dev_root,
        )


def test_validate_rejects_shared_device_leaks_and_missing_control_nodes(tmp_path):
    base_devices = {"0": ["/dev/davinci0"], "1": ["/dev/davinci1"]}

    for missing_control in ("/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"):
        controls = [
            path
            for path in ("/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc")
            if path != missing_control
        ]
        with pytest.raises(ValueError, match="missing mandatory control nodes"):
            validate_confinement_plan(
                {
                    "device_ids": ["0", "1"],
                    "device_paths": base_devices,
                    "shared_device_paths": controls,
                    "runtime_paths": [],
                }
            )

    dangling_to_davinci0 = tmp_path / "alias_davinci0"
    dangling_to_davinci0.symlink_to("/dev/davinci0")
    dir_to_dev = tmp_path / "dev_alias"
    dir_to_dev.symlink_to("/dev")

    bad_shared_lists = [
        ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc", "/dev/davinci0"],
        ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc", "/dev/davinci7"],
        ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc", "/dev/davinci_extra"],
        ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc", "/dev/davinci"],
        ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc", "/dev/davinci0/sub"],
        ["/dev/./davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"],
        ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc", "/dev"],
        ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc", "/etc/passwd"],
        ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc", "/dev/hisi_hdc"],
        ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc", str(dangling_to_davinci0)],
        ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc", str(dir_to_dev / "davinci0")],
        [],
        None,
        "/dev/davinci_manager",
    ]
    for bad_shared in bad_shared_lists:
        with pytest.raises(ValueError):
            validate_confinement_plan(
                {
                    "device_ids": ["0", "1"],
                    "device_paths": base_devices,
                    "shared_device_paths": bad_shared,
                    "runtime_paths": [],
                }
            )

    validate_confinement_plan(
        {
            "device_ids": ["0", "1"],
            "device_paths": base_devices,
            "shared_device_paths": [
                "/dev/davinci_manager",
                "/dev/devmm_svm",
                "/dev/hisi_hdc",
                "/dev/ummu/tid",
            ],
            "runtime_paths": [],
        }
    )

    dev_root = tmp_path / "custom_dev"
    dev_root.mkdir()
    (dev_root / "davinci2").write_text("", encoding="utf-8")
    (dev_root / "sneaky_ctl").symlink_to(dev_root / "davinci2")
    with pytest.raises(ValueError, match="davinci"):
        validate_confinement_plan(
            {
                "device_ids": ["0"],
                "device_paths": {"0": [str(dev_root / "davinci0")]},
                "shared_device_paths": [
                    str(dev_root / "davinci_manager"),
                    str(dev_root / "devmm_svm"),
                    str(dev_root / "hisi_hdc"),
                    str(dev_root / "sneaky_ctl"),
                ],
                "runtime_paths": [],
            },
            dev_root=dev_root,
        )


def test_runtime_paths_reject_broad_roots_dev_tree_and_symlinks(tmp_path):
    dev_root = tmp_path / "dev"
    dev_root.mkdir()
    (dev_root / "davinci3").write_text("", encoding="utf-8")
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()

    symlink_to_sys_davinci3 = runtime_dir / "to_sys_davinci3"
    symlink_to_sys_davinci3.symlink_to("/dev/davinci3")

    symlink_to_custom_davinci3 = runtime_dir / "to_custom_davinci3"
    symlink_to_custom_davinci3.symlink_to(dev_root / "davinci3")

    rel_symlink_to_dev = runtime_dir / "rel_to_sys_davinci3"
    target = Path("/dev/davinci3").resolve(strict=False)
    rel_symlink_to_dev.symlink_to(os.path.relpath(target, start=runtime_dir.resolve()))
    assert not rel_symlink_to_dev.readlink().is_absolute()
    assert rel_symlink_to_dev.resolve() == symlink_to_sys_davinci3.resolve() == target

    dir_symlink_to_dev = runtime_dir / "dir_to_dev"
    dir_symlink_to_dev.symlink_to("/dev")

    symlink_to_dev_root = runtime_dir / "to_dev_root"
    symlink_to_dev_root.symlink_to("/dev")

    symlink_to_etc = runtime_dir / "to_etc"
    symlink_to_etc.symlink_to("/etc")

    symlink_to_usr = runtime_dir / "to_usr"
    symlink_to_usr.symlink_to("/usr")

    symlink_to_root = runtime_dir / "to_root"
    symlink_to_root.symlink_to("/")

    loop_a = runtime_dir / "loop_a"
    loop_b = runtime_dir / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    bad_runtime_entries = [
        "/",
        "/usr",
        "/etc",
        "/dev",
        "/dev/davinci0",
        "/dev/davinci3",
        "/dev/davinci_manager",
        "/dev/null",
        "/dev/shm",
        str(dev_root),
        str(dev_root / "davinci3"),
        str(dev_root / "other"),
        str(tmp_path),
        "opt/cann",
        "./cann",
        "../etc",
        "/opt/cann/",
        "/opt//cann",
        "/opt/./cann",
        "/opt/a/../cann",
        "//opt/cann",
        "",
        " ",
        "/opt/cann\x00",
        str(symlink_to_sys_davinci3),
        str(symlink_to_custom_davinci3),
        str(rel_symlink_to_dev),
        str(dir_symlink_to_dev / "davinci3"),
        str(symlink_to_dev_root),
        str(symlink_to_etc),
        str(symlink_to_usr),
        str(symlink_to_root),
        str(loop_a),
    ]

    for bad_entry in bad_runtime_entries:
        with pytest.raises(ValueError, match="."):
            build_confinement_view(["0"], runtime_paths=[bad_entry], dev_root=dev_root)
        with pytest.raises(ValueError, match="."):
            validate_confinement_plan(
                {
                    "device_ids": ["0"],
                    "device_paths": {"0": [str(dev_root / "davinci0")]},
                    "shared_device_paths": [
                        str(dev_root / "davinci_manager"),
                        str(dev_root / "devmm_svm"),
                        str(dev_root / "hisi_hdc"),
                    ],
                    "runtime_paths": [bad_entry],
                },
                dev_root=dev_root,
            )

    for bad_container in ("/opt/cann", None, [123], [None], ["/opt/cann", "/opt/cann"]):
        with pytest.raises(ValueError):
            validate_confinement_plan(
                {
                    "device_ids": ["0"],
                    "device_paths": {"0": ["/dev/davinci0"]},
                    "shared_device_paths": [
                        "/dev/davinci_manager",
                        "/dev/devmm_svm",
                        "/dev/hisi_hdc",
                    ],
                    "runtime_paths": bad_container,
                }
            )


def test_prepare_round_validates_ascend_confinement_in_off_and_hccs_modes(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(
        incumbent,
        "10",
        "10",
        env_var="ASCEND_RT_VISIBLE_DEVICES",
        allowed={"6", "7", "6,7"},
    )
    symlink_to_dev = tmp_path / "sneaky_runtime"
    symlink_to_dev.symlink_to("/dev/davinci3")

    valid_view = build_confinement_view(["0", "6", "7"])
    ok_off = tmp_path / "ok-off"
    plan_off = prepare_round(
        _round_spec(device_ids=["0", "6", "7"], **valid_view),
        incumbent,
        ok_off,
        topology_mode="off",
    )
    assert plan_off["device_paths"] == valid_view["device_paths"]
    assert plan_off["shared_device_paths"] == valid_view["shared_device_paths"]
    assert plan_off["runtime_paths"] == valid_view["runtime_paths"]

    ok_hccs = tmp_path / "ok-hccs"
    plan_hccs = prepare_round(
        _round_spec(device_ids=["0", "6", "7"], **valid_view),
        incumbent,
        ok_hccs,
        topology_mode="ascend_hccs",
        command=_make_command(A2_INFO_STDOUT, A2_TOPO_STDOUT),
    )
    assert plan_hccs["device_groups"] == [["0"], ["6", "7"]]
    assert plan_hccs["device_paths"] == valid_view["device_paths"]

    bad_overrides = [
        {"runtime_paths": ["/dev"]},
        {"runtime_paths": [str(symlink_to_dev)]},
        {
            "device_paths": {
                "0": ["/dev/davinci0", "/dev/davinci6"],
                "6": ["/dev/davinci6"],
                "7": ["/dev/davinci7"],
            },
            "shared_device_paths": ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"],
            "runtime_paths": [],
        },
        {
            "device_paths": {
                "0": ["/dev/davinci0"],
                "6": ["/dev/davinci6"],
                "7": ["/dev/davinci7"],
            },
            "shared_device_paths": ["/dev/davinci_manager", "/dev/devmm_svm"],
            "runtime_paths": [],
        },
        {
            "backend": " ascend ",
            "device_paths": {
                "0": ["/dev/davinci0"],
                "6": ["/dev/davinci6"],
                "7": ["/dev/davinci7"],
            },
            "shared_device_paths": [
                "/dev/davinci_manager",
                "/dev/devmm_svm",
                "/dev/hisi_hdc",
                "/dev/davinci0",
            ],
            "runtime_paths": [],
        },
    ]

    for idx, overrides in enumerate(bad_overrides):
        bad_off = tmp_path / f"bad-off-{idx}"
        with pytest.raises(ValueError):
            prepare_round(
                _round_spec(device_ids=["0", "6", "7"], **overrides),
                incumbent,
                bad_off,
                topology_mode="off",
            )
        assert not (bad_off / "round-plan.json").exists()

    seen: list[list[str]] = []
    bad_hccs = tmp_path / "bad-hccs"
    with pytest.raises(ValueError):
        prepare_round(
            _round_spec(device_ids=["0", "6", "7"], runtime_paths=[str(symlink_to_dev)]),
            incumbent,
            bad_hccs,
            topology_mode="ascend_hccs",
            command=_make_command(A2_INFO_STDOUT, A2_TOPO_STDOUT, seen=seen),
        )
    assert seen == []
    assert not (bad_hccs / "round-plan.json").exists()


def test_serve_and_close_reject_bad_ascend_confinement_before_lease_or_ledger(tmp_path):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10", env_var="ASCEND_RT_VISIBLE_DEVICES", allowed={"6", "7"})
    work = tmp_path / "work"
    _sum_tree(work, "8", "10", env_var="ASCEND_RT_VISIBLE_DEVICES", allowed={"6", "7"})

    symlink_to_davinci3 = tmp_path / "cann_link"
    symlink_to_davinci3.symlink_to("/dev/davinci3")

    valid_view = build_confinement_view(["6", "7"])
    bad_cases = [
        (
            "sibling_in_device_paths",
            {
                **valid_view,
                "device_paths": {
                    "6": ["/dev/davinci6", "/dev/davinci7"],
                    "7": ["/dev/davinci7"],
                },
            },
            "davinci6",
        ),
        (
            "davinci_in_shared_device_paths",
            {
                **valid_view,
                "shared_device_paths": [
                    "/dev/davinci_manager",
                    "/dev/devmm_svm",
                    "/dev/hisi_hdc",
                    "/dev/davinci6",
                ],
            },
            "davinci",
        ),
        (
            "missing_hisi_hdc",
            {
                **valid_view,
                "shared_device_paths": ["/dev/davinci_manager", "/dev/devmm_svm"],
            },
            "hisi_hdc",
        ),
        (
            "dev_in_runtime_paths",
            {**valid_view, "runtime_paths": ["/dev"]},
            "broad root",
        ),
        (
            "usr_in_runtime_paths",
            {**valid_view, "runtime_paths": ["/usr"]},
            "broad root",
        ),
        (
            "symlink_to_davinci3_in_runtime_paths",
            {**valid_view, "runtime_paths": [str(symlink_to_davinci3)]},
            "device tree",
        ),
        (
            "only_runtime_paths_declared",
            {"runtime_paths": ["/usr/local/Ascend/driver"]},
            "missing device IDs",
        ),
    ]

    for name, overrides, expected_text in bad_cases:
        round_dir = tmp_path / name
        prepare_parallel_round(_round_spec(**overrides), incumbent, round_dir)
        ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

        served = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
        assert served["status"] == "rejected", name
        assert expected_text in served["reason"], (name, served["reason"])
        assert not (round_dir / "leases").exists(), name
        assert not (round_dir / "ledgers").exists(), name
        assert not (round_dir / "results").exists(), name

        closed = close_round(
            round_dir, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
        assert closed["status"] == "refused", name
        assert expected_text in closed["reason"], (name, closed["reason"])
        assert not (round_dir / "close.json").exists(), name
        assert not (round_dir / "leases").exists(), name

    tampered_dir = tmp_path / "tampered-root-runtime"
    prepare_parallel_round(_round_spec(**valid_view), incumbent, tampered_dir)
    plan_file = tampered_dir / "round-plan.json"
    tampered = json.loads(plan_file.read_text(encoding="utf-8"))
    tampered["runtime_paths"] = ["/"]
    plan_file.write_text(json.dumps(tampered), encoding="utf-8")
    ticket = submit_parallel_ticket(tampered_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    served = serve_ticket(
        tampered_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
    )
    assert served["status"] == "rejected"
    assert not (tampered_dir / "leases").exists()
    assert not (tampered_dir / "ledgers").exists()


def test_valid_ascend_confinement_plan_serves_and_closes_with_fixture_backend(
    tmp_path, monkeypatch
):
    incumbent = tmp_path / "incumbent"
    _sum_tree(incumbent, "10", "10", env_var="ASCEND_RT_VISIBLE_DEVICES", allowed={"6", "7"})
    work = tmp_path / "work"
    _sum_tree(work, "8", "10", env_var="ASCEND_RT_VISIBLE_DEVICES", allowed={"6", "7"})

    view = build_confinement_view(["6", "7"])
    round_dir = tmp_path / "round-valid"
    prepare_round(_round_spec(**view), incumbent, round_dir)
    ticket = submit_parallel_ticket(round_dir, "L1", incumbent, work, now=WHEN)["ticket"]

    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    real_confined = parallel_round_manager.confined_execute
    observed_views: list[tuple[tuple[Path, ...], tuple[Path, ...], dict]] = []

    def spy_confined(*args, **kwargs):
        observed_views.append(
            (
                tuple(kwargs.get("device_paths") or ()),
                tuple(kwargs.get("runtime_paths") or ()),
                dict(kwargs.get("env") or {}),
            )
        )
        return real_confined(*args, **kwargs)

    monkeypatch.setattr(parallel_round_manager, "confined_execute", spy_confined)

    with _patch_npu_smi(A2_910B4_CAPTURE):
        measured = serve_ticket(
            round_dir, ticket, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
        assert measured["status"] == "measured"
        assert measured["verdict"] == "PASS"
        assert measured["devices"] == ["6"]
        assert observed_views
        for devices, runtime, env in observed_views:
            assert devices == (
                Path("/dev/davinci_manager"),
                Path("/dev/devmm_svm"),
                Path("/dev/hisi_hdc"),
                Path("/dev/davinci6"),
            )
            assert Path("/dev/davinci7") not in devices
            assert runtime == tuple(Path(path) for path in view["runtime_paths"])
            assert env == {"ASCEND_RT_VISIBLE_DEVICES": "6"}

        observed_views.clear()
        closed = close_round(
            round_dir, incumbent, backend=FixtureBackend(), now=WHEN, clock=_clock
        )
        assert closed["status"] == "closed"
        assert closed["accepted"] is True
        assert observed_views
        for devices, runtime, env in observed_views:
            held = env["ASCEND_RT_VISIBLE_DEVICES"]
            other = "7" if held == "6" else "6"
            assert devices == (
                Path("/dev/davinci_manager"),
                Path("/dev/devmm_svm"),
                Path("/dev/hisi_hdc"),
                Path(f"/dev/davinci{held}"),
            )
            assert Path(f"/dev/davinci{other}") not in devices
            assert runtime == tuple(Path(path) for path in view["runtime_paths"])


def test_plans_without_confinement_and_cuda_plans_stay_unchanged(tmp_path, monkeypatch):
    incumbent_ascend = tmp_path / "inc-ascend"
    _sum_tree(
        incumbent_ascend, "10", "10", env_var="ASCEND_RT_VISIBLE_DEVICES", allowed={"6", "7"}
    )
    work_ascend = tmp_path / "work-ascend"
    _sum_tree(work_ascend, "8", "10", env_var="ASCEND_RT_VISIBLE_DEVICES", allowed={"6", "7"})

    ascend_bare_dir = tmp_path / "ascend-bare"
    ascend_empty_dir = tmp_path / "ascend-empty"
    plan_bare = prepare_round(_round_spec(), incumbent_ascend, ascend_bare_dir)
    plan_empty = prepare_round(
        _round_spec(device_paths={}, shared_device_paths=[], runtime_paths=[]),
        incumbent_ascend,
        ascend_empty_dir,
    )
    assert plan_bare["round_digest"] == plan_empty["round_digest"]
    ticket_a = submit_parallel_ticket(
        ascend_bare_dir, "L1", incumbent_ascend, work_ascend, now=WHEN
    )["ticket"]
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    with _patch_npu_smi(A2_910B4_CAPTURE):
        served_a = serve_ticket(
            ascend_bare_dir,
            ticket_a,
            incumbent_ascend,
            backend=FixtureBackend(),
            now=WHEN,
            clock=_clock,
        )
        assert served_a["status"] == "measured"
        assert served_a["verdict"] == "PASS"

    incumbent_cuda = tmp_path / "inc-cuda"
    _sum_tree(incumbent_cuda, "10", "10", env_var="CUDA_VISIBLE_DEVICES", allowed={"cpu-0"})
    work_cuda = tmp_path / "work-cuda"
    _sum_tree(work_cuda, "8", "10", env_var="CUDA_VISIBLE_DEVICES", allowed={"cpu-0"})

    cuda_base = _round_spec(
        device_ids=["cpu-0"],
        device_model=None,
        env={"CUDA_VISIBLE_DEVICES": "{device}"},
        validation=[
            sys.executable,
            "-c",
            "import os; assert os.environ.get('CUDA_VISIBLE_DEVICES') == 'cpu-0'",
        ],
        device_paths={"cpu-0": ["/dev/fake0"]},
        shared_device_paths=["/dev/fakectl"],
        runtime_paths=["/dev", "/opt/driver"],
    )
    cuda_base.pop("backend")

    dir_no_backend = tmp_path / "no-backend"
    dir_cuda_explicit = tmp_path / "cuda-explicit"
    dir_legacy = tmp_path / "cuda-legacy"
    plan_no_backend = prepare_round(cuda_base, incumbent_cuda, dir_no_backend)
    plan_cuda = prepare_round({**cuda_base, "backend": "cuda"}, incumbent_cuda, dir_cuda_explicit)
    plan_legacy = prepare_parallel_round(cuda_base, incumbent_cuda, dir_legacy)

    assert plan_no_backend["round_digest"] == plan_legacy["round_digest"]
    assert plan_cuda["round_digest"] == plan_legacy["round_digest"]
    assert (dir_no_backend / "round-plan.json").read_bytes() == (
        dir_legacy / "round-plan.json"
    ).read_bytes()
    assert (dir_cuda_explicit / "round-plan.json").read_bytes() == (
        dir_legacy / "round-plan.json"
    ).read_bytes()

    ticket_c = submit_parallel_ticket(
        dir_cuda_explicit, "L1", incumbent_cuda, work_cuda, now=WHEN
    )["ticket"]
    served_c = serve_ticket(
        dir_cuda_explicit,
        ticket_c,
        incumbent_cuda,
        backend=FixtureBackend(),
        now=WHEN,
        clock=_clock,
    )
    assert served_c["status"] == "measured"
    assert served_c["verdict"] == "PASS"
