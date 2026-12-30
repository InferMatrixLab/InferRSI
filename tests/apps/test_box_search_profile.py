"""PR 1 acceptance: Box profile parsing stays identical after the CLI extraction."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import venv
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import box_search_profile, campaign_intake
from inferrsi.apps.cli import main as cli_main
from inferrsi.apps.cli.arguments import parser as cli_parser
from inferrsi.harness.executor.serving.box_search import (
    BoxSearchProfile,
    conditions_digest,
    protocol_digest,
)
from inferrsi.harness.manager._runtime import session_runtime_digest, source_files
from inferrsi.harness.records.atomic_json import atomic_write_json
from inferrsi.harness.records.service_io import ROUND_PROFILE_PATH
from tests.fixtures.campaign_intake import approved_start, write_start_record
from tests.fixtures.service_reuse import settings
from tests.fixtures.target_review import service_review
from tests.harness.test_managed_box_search import campaign

REPO = Path(__file__).resolve().parents[2]
POSIX = os.name == "posix" and hasattr(socket, "AF_UNIX")


def _write_profile(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return path


def _base_payload(**overrides):
    payload = dict(
        id="fixture", qualification="cpu", device="cpu", conditions_digest="conditions",
        protocol_digest="protocol", workload="work", workload_input=1, reset_items=[],
        warmup_requests=0, participant="worker", module="engine", module_path="engine.py",
        targets=["predict"],
    )
    payload.update(overrides)
    return payload


def test_parser_rejects_malformed_missing_and_absent_inputs(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="regular JSON file"):
        box_search_profile._box_search_profile(missing)

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="UTF-8 JSON object"):
        box_search_profile._box_search_profile(malformed)

    not_object = tmp_path / "array.json"
    not_object.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="UTF-8 JSON object"):
        box_search_profile._box_search_profile(not_object)

    incomplete = tmp_path / "missing-field.json"
    payload = _base_payload()
    payload.pop("module")
    _write_profile(incomplete, payload)
    with pytest.raises(ValueError, match="missing module"):
        box_search_profile._box_search_profile(incomplete)


def test_parser_accepts_paths_with_spaces(tmp_path):
    directory = tmp_path / "profile dir"
    path = _write_profile(directory / "box profile.json", _base_payload())
    profile = box_search_profile._box_search_profile(path)
    assert profile.module == "engine"
    assert profile.registration.startswith("sha256:")


@pytest.mark.skipif(not POSIX, reason="private Unix socket fixture")
def test_screen_candidates_maps_profiles_with_and_without_round_qualification(
    tmp_path, monkeypatch,
):
    root, _, candidates, profile, lease = campaign(tmp_path)
    qualified = replace(profile, round_qualification="cpu-formal")
    unqualified_path = tmp_path / "screen-unqualified.json"
    qualified_path = tmp_path / "screen-qualified.json"
    atomic_write_json(unqualified_path, asdict(profile))
    atomic_write_json(qualified_path, asdict(qualified))
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))

    for path, expected in (
        (unqualified_path, profile),
        (qualified_path, qualified),
    ):
        args = cli_parser().parse_args([
            "session", "screen-candidates",
            "--session", str(root),
            "--candidate", str(candidates[0][0]),
            "--box-profile", str(path),
            "--box-lease-dir", str(lease.directory),
        ])
        from inferrsi.apps import cli

        profiles, bound_lease = cli._box_search_runtime(args)
        assert set(profiles) == {expected.registration}
        assert profiles[expected.registration].registration == expected.registration
        assert bound_lease.directory == lease.directory.resolve()
        assert expected.round_qualification == (
            None if path == unqualified_path else "cpu-formal"
        )
        assert profile.registration != qualified.registration

    assert cli_main([
        "session", "screen-candidates",
        "--session", str(root),
        "--candidate", str(candidates[0][0]),
        "--box-profile", str(unqualified_path),
        "--box-lease-dir", str(lease.directory),
    ]) == 0


def _formal_start(tmp_path: Path, *, round_qualification: str | None):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir()
    protocol.mkdir()
    subprocess.check_call(["git", "-C", str(repo), "init", "-q"])
    (repo / "engine.py").write_text("def predict(value):\n    return value + 1, 100\n")
    subprocess.check_call(
        ["git", "-C", str(repo), "-c", "user.name=Fixture",
         "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
         "add", "."],
    )
    subprocess.check_call(
        ["git", "-C", str(repo), "-c", "user.name=Fixture",
         "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
         "commit", "-qm", "Synthetic service version"],
    )
    baseline = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True,
    ).strip()

    configuration = settings()
    configuration["reference_guard"] = {"disabled": True, "reason": "CPU fixture"}
    configuration["commands"].pop("profile")
    configuration["conditions"]["effective_config"] = {"fault": None}
    configuration["sampling"]["stage_timeout_seconds"] = 10.0
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2}
    ]
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]
    shutil.copyfile(REPO / "tests/fixtures/box_serving_protocol.py", protocol / "protocol.py")
    profile = BoxSearchProfile(
        id="cpu-fixture", qualification="synthetic-cpu-conformance",
        device="cpu-fixture-device",
        conditions_digest=conditions_digest(configuration["conditions"]),
        protocol_digest=protocol_digest(
            protocol, configuration, python=sys.executable, prefix=[],
        ),
        module="engine", module_path="engine.py", targets=("predict",),
        workload="predict", workload_input=1, reset_items=("requests",),
        warmup_requests=1, participant="cpu-fixture-process",
        round_qualification=round_qualification,
    )
    configuration["box_search_profile"] = profile.registration
    configuration_path = tmp_path / "evaluation.json"
    atomic_write_json(configuration_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Formal Box profile fixture.\n", encoding="utf-8")
    review = service_review(
        root, configuration["conditions"], baseline, configuration, protocol,
        python=sys.executable, evaluation_prefix=[],
    )
    profile_path = tmp_path / "box-profile.json"
    atomic_write_json(profile_path, asdict(profile))
    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    arguments = [
        "session", "start", "project", "--session", str(root),
        "--repo", str(repo), "--include", "engine.py", "--protocol", str(protocol),
        "--instructions", str(instructions), "--evaluation-config", str(configuration_path),
        "--target-review", str(review), "--rounds", "1", "--max-minutes", "4",
        "--evaluation-timeout-seconds", "15", "--final-reserve-seconds", "30",
        "--python", sys.executable, "--box-profile", str(profile_path),
    ]
    return root, profile, arguments, lease_dir


@pytest.mark.skipif(not POSIX, reason="private Unix socket fixture")
def test_formal_intake_rejects_profile_missing_round_qualification(
    tmp_path, capsys, monkeypatch,
):
    root, _, arguments, lease_dir = _formal_start(tmp_path, round_qualification=None)
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))
    record = write_start_record(arguments, overrides={"protocol.hot_reload_box": "on"})
    assert cli_main([*arguments, "--intake", str(record), "--prepare-intake"]) == 2
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["status"] == "blocked"
    assert blocked["reason"] == "unqualified_box_profile"
    assert not root.exists()
    assert not (root / ROUND_PROFILE_PATH).exists()
    assert not list(tmp_path.glob("**/frozen/box-round-profile.json"))


@pytest.mark.skipif(not POSIX, reason="private Unix socket fixture")
def test_formal_intake_writes_qualified_profile_bytes(tmp_path, capsys, monkeypatch):
    root, profile, arguments, lease_dir = _formal_start(
        tmp_path, round_qualification="cpu-formal",
    )
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))
    launch = approved_start(arguments, overrides={"protocol.hot_reload_box": "on"})
    capsys.readouterr()
    assert cli_main(launch) == 0
    started = json.loads(capsys.readouterr().out)
    assert started["state"] == "needs_baseline"
    frozen = root / ROUND_PROFILE_PATH
    expected = tmp_path / "expected-profile.json"
    atomic_write_json(expected, asdict(profile))
    assert frozen.read_bytes() == expected.read_bytes()
    assert frozen.stat().st_mode & 0o222 == 0


@pytest.mark.skipif(not POSIX, reason="private Unix socket fixture")
def test_formal_path_rejects_profiles_without_unix_sockets(tmp_path, capsys, monkeypatch):
    from inferrsi.harness.executor.serving import box_search

    root, profile, arguments, lease_dir = _formal_start(
        tmp_path, round_qualification="cpu-formal",
    )
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))
    monkeypatch.delattr(box_search.socket, "AF_UNIX")
    record = write_start_record(arguments, overrides={"protocol.hot_reload_box": "on"})
    assert cli_main([*arguments, "--intake", str(record), "--prepare-intake"]) == 2
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["reason"] == "unqualified_box_profile"
    assert not root.exists()
    assert profile.round_qualification == "cpu-formal"


def test_dynamic_adapter_and_absent_profile_do_not_read_static_files(monkeypatch, tmp_path):
    reads = []
    qualifications = []

    def forbidden(path):
        reads.append(path)
        raise AssertionError("static profile files must not be read")

    @dataclass
    class FakeAdapter:
        registration: str = "sha256:" + "a" * 64
        native_serve: dict | None = None
        modules: tuple = ()
        conditions_digest: str = ""
        protocol_digest: str = ""

        def supports(self, *args, **kwargs):
            return True

    def qualified(staged, plan, anchor, raw):
        qualifications.append(raw)
        return FakeAdapter()

    monkeypatch.setattr(box_search_profile, "_box_search_profile", forbidden)
    monkeypatch.setattr(
        "inferrsi.harness.executor.serving.box_search.qualified_runtime_box_adapter",
        qualified,
    )
    monkeypatch.setattr(
        "inferrsi.harness.executor.device_lease.resolve_box_lease_dir",
        lambda *args, **kwargs: tmp_path / "leases",
    )

    dynamic_plan = {
        "evaluation_settings": {
            "conditions": {},
            "box_adapter": {"qualified_registration": "sha256:" + "a" * 64},
        },
        "box_round": {},
    }
    args = SimpleNamespace(box_profile=None)
    assert campaign_intake._freeze_box_round(args, tmp_path, dynamic_plan) is None
    assert campaign_intake._freeze_box_round(args, tmp_path, dynamic_plan) is None
    assert reads == []
    assert len(qualifications) == 2
    assert not (tmp_path / ROUND_PROFILE_PATH).exists()

    absent_plan = {"evaluation_settings": {"conditions": {}}, "box_round": {}}
    assert campaign_intake._freeze_box_round(args, tmp_path, absent_plan) is None
    assert reads == []
    assert len(qualifications) == 2
    assert "box_round" in absent_plan
    assert absent_plan["box_round"]["reason"] == "unsupported_local_box_deployment"


@pytest.fixture
def local_round(tmp_path, monkeypatch):
    if not POSIX:
        pytest.skip("native serving requires Unix sockets")
    from inferrsi.harness.executor.serving.hardware import configure_hardware

    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,3")
    monkeypatch.delenv("ASCEND_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NPU_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        "inferrsi.box.repos.vllm_ascend.zygote_campaign.discover_ascend_container_devices",
        lambda: None,
    )
    config = settings()
    config["conditions"]["runtime"] = "vllm-ascend"
    configure_hardware(config, {"default_profile": "tp2", "hardware_profiles": {"tp2": {
        "devices": 2, "parallelism": {"tp": 2, "dp": 1, "pp": 1, "expert_parallel": False},
        "serve_args": ["--enforce-eager", "--tensor-parallel-size=2", "--max-model-len", "128",
                       "--disable-prefix-caching"],
    }}})
    (tmp_path / "frozen/protocol").mkdir(parents=True)
    (tmp_path / "frozen/protocol/serve.py").touch()
    package = tmp_path / "frozen/baseline/src/vllm_ascend"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    plan = {
        "baseline_path": "frozen/baseline", "evaluation_settings": config,
        "python": sys.executable, "evaluation_prefix": [],
        "comparison": {"protocol": "reference_then_candidate"},
        "service_lifetime": {"scope": "attempt"},
    }

    def freeze():
        atomic_write_json(tmp_path / "frozen/evaluation.json", config)
        args = SimpleNamespace(box_profile=None)
        assert campaign_intake._freeze_box_round(args, tmp_path, plan) is None
        return plan["box_round"]

    return plan, config["conditions"]["effective_config"], freeze


def test_local_round_uses_the_frozen_service_deployment(local_round, monkeypatch):
    plan, config, freeze = local_round
    frozen = freeze()
    assert frozen["native_tensor_parallel_size"] == 2
    adapter = frozen["adapter"]
    assert adapter["device"] == "npu-2,npu-3"
    assert adapter["workload_input"]["witness_policy"] == "all_ranks"
    native = adapter["native_serve"]
    assert native["source_roots"] == {"vllm_ascend": "{candidate}/src/vllm_ascend"}
    assert native["serve_args"] == ["--max-model-len", "128"]
    assert native["engine_args"] == {
        "enforce_eager": True, "enable_prefix_caching": False, "tensor_parallel_size": 2,
    }

    plan["comparison"]["reference_guard"] = {"short_check": {}}
    assert freeze()["reason"] == "incompatible_local_box_protocol"
    del plan["comparison"]["reference_guard"]
    monkeypatch.delenv("INFERRSI_BOX_LEASE_DIR")
    assert freeze()["reason"] == "box_lease_unavailable"
    config["hardware_profile"]["serve_args"].pop(0)
    assert freeze()["reason"] == "unsupported_local_box_deployment"


@pytest.mark.parametrize("flag", [
    ["--worker-extension-cls", "fixture.Worker"], ["--worker-extension-cls=fixture.Worker"],
])
def test_native_round_preserves_existing_engine_options(local_round, tmp_path, flag, monkeypatch):
    from inferrsi.box.repos.vllm_common import NativeHttpVllmLab, VllmConfig

    plan, config, freeze = local_round
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    plan["evaluation_settings"]["conditions"]["runtime"] = "vllm"
    overrides = dict(max_num_seqs=7, kv_cache_dtype="fp8", gpu_memory_utilization=0.65,
                     quantization="awq")
    config.update(overrides)
    args = config["hardware_profile"]["serve_args"]
    args.extend(flag)
    native = freeze()["adapter"]["native_serve"]
    lab = NativeHttpVllmLab(
        VllmConfig(native["model"], engine_args=native["engine_args"]), "fixture", None,
        serve_args=tuple(native["serve_args"]),
    )
    argv = lab._argv(tmp_path / "env", tmp_path / "uds")
    for key, value in dict(overrides, worker_extension_cls="fixture.Worker").items():
        option = "--" + key.replace("_", "-")
        assert argv.count(option) == 1 and argv[argv.index(option) + 1] == str(value)
    args.extend(["--max-num-seqs", "8"])
    assert freeze()["reason"] == "unsupported_local_box_deployment"
    del args[-2:]
    config["engine_args"] = {"worker_extension_cls": "other.Worker"}
    assert freeze()["reason"] == "unsupported_local_box_deployment"


def test_local_round_uses_launch_prefix_and_physical_assignment(local_round, tmp_path, monkeypatch):
    from inferrsi.harness.executor.serving.box_search import qualified_runtime_box_adapter

    plan, _, freeze = local_round
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    plan["evaluation_prefix"] = ["env", "ASCEND_RT_VISIBLE_DEVICES=2,3"]
    assert freeze()["adapter"]["device"] == "npu-2,npu-3"
    plan["evaluation_prefix"] = ["env", "ASCEND_RT_VISIBLE_DEVICES=4,5"]
    assert freeze()["reason"] == "unsupported_local_box_deployment"

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(
        "inferrsi.box.repos.vllm_ascend.zygote_campaign.discover_ascend_container_devices",
        lambda: (4, 5),
    )
    plan["evaluation_prefix"] = []
    parent = {"protocol_path": "frozen/protocol",
              "conditions": plan["evaluation_settings"]["conditions"]}
    raw = freeze()["adapter"]
    assert raw["device"] == "npu-4,npu-5"
    profile = qualified_runtime_box_adapter(tmp_path, plan, parent, raw)
    for group, expected in ((["0", "1"], True), (["1", "0"], False)):
        job = {**parent, "service_devices": group}
        assert profile.supports(tmp_path, plan, parent, (job,), formal=True) is expected


def _local_job(plan, kind, group=None):
    parent = {"protocol_path": "frozen/protocol",
              "conditions": plan["evaluation_settings"]["conditions"]}
    return {**parent, "kind": kind, "parent": parent, "started_at": 0, "attempt_id": "test",
            "service_devices": group, "reference_guard_before": {}}


@pytest.mark.parametrize(("kind", "group"), [
    ("round", ["2", "3"]), ("final", ["2", "3"]), ("round", None),
])
def test_local_round_cold_launch_contends_with_hot_lease(
    local_round, tmp_path, monkeypatch, kind, group,
):
    from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
    from inferrsi.harness.executor.serving import _attempt
    from inferrsi.harness.manager import _state

    plan, _, freeze = local_round
    plan["comparison"]["reference_guard"] = {"short_check": {}}
    frozen = freeze()
    assert frozen["reason"] == "incompatible_local_box_protocol"
    lease = DeviceLease(Path(frozen["lease_dir"]))
    pending = _local_job(plan, kind, group)

    def check_locks(*args, **kwargs):
        for key in frozen["adapter"]["device"].split(","):
            with pytest.raises(LeaseError, match="busy"):
                lease.acquire(key)
        return {"cleanup_verified": True, "evaluation_path": "cold"}

    monkeypatch.setattr(_attempt, "_execute_stages", check_locks)
    result = _state._service_execute(tmp_path, tmp_path, plan, {"pending": pending}, 0)
    assert result["evaluation_path"] == "cold"
    if kind == "round":
        assert result["box_fallback"]["reason"] == "incompatible_local_box_protocol"
    with lease.acquire("npu-2"), pytest.raises(LeaseError, match="busy"):
        _state._service_execute(tmp_path, tmp_path, plan, {"pending": pending}, 0)


@pytest.mark.parametrize("kind", ["round", "final"])
@pytest.mark.parametrize("conflict", [
    "no_directory", "late_directory", "lease_directory", "assigned_devices", "unknown_devices",
])
def test_local_round_ownership_conflict_never_launches(
    local_round, tmp_path, monkeypatch, kind, conflict,
):
    from inferrsi.harness.executor.serving import _attempt
    from inferrsi.harness.manager import _state

    plan, _, freeze = local_round
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    plan["evaluation_prefix"] = ["env", "ASCEND_RT_VISIBLE_DEVICES=2,3"]
    if conflict in ("no_directory", "late_directory"):
        monkeypatch.delenv("INFERRSI_BOX_LEASE_DIR")
    frozen = freeze()
    pending = _local_job(plan, kind)
    reason = "box_lease_unavailable"
    if conflict in ("no_directory", "late_directory"):
        assert frozen["reason"] == reason and "lease_dir" not in frozen
        if conflict == "late_directory":
            monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "late"))
            pending["service_devices"] = ["2", "3"]
    elif conflict == "lease_directory":
        monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "other"))
    else:
        pending["service_devices"] = ["0", "1"]
        if conflict == "unknown_devices":
            monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES")
            pending["service_devices"] = ["card-a", "card-b"]
        reason = "incompatible_local_box_deployment"

    monkeypatch.setattr(_attempt, "_execute_stages",
                        lambda *a, **kw: pytest.fail("unverified device ownership"))
    result = _state._service_execute(tmp_path, tmp_path, plan, {"pending": pending}, 0)
    assert result["assessment"]["verdict"] == "INCONCLUSIVE"
    assert result["assessment"]["reason"] == "box_lease_unavailable"
    assert result["cleanup_verified"] and not result["steps"]
    if kind == "round":
        assert result["box_fallback"]["reason"] == reason


def test_session_runtime_digest_ignores_cli_profile_module():
    from importlib.resources import files

    root = Path(str(files("inferrsi")))
    sources = source_files(root)
    assert not any(name.startswith("apps/cli/") for name in sources)
    digest = session_runtime_digest()
    assert len(digest) == 64


@pytest.mark.skipif(not POSIX, reason="POSIX source, wheel and subprocess check")
def test_posix_profile_parse_matches_source_wheel_and_subprocess(tmp_path):
    path = _write_profile(tmp_path / "posix profile.json", _base_payload())
    source_profile = box_search_profile._box_search_profile(path)
    source_registration = source_profile.registration

    script = (
        "from pathlib import Path\n"
        "from inferrsi.apps.cli.box_search_profile import _box_search_profile\n"
        f"print(_box_search_profile(Path({str(path)!r})).registration)\n"
    )
    subprocess_registration = subprocess.check_output(
        [sys.executable, "-c", script],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        text=True,
    ).strip()
    assert subprocess_registration == source_registration

    dist = tmp_path / "dist"
    dist.mkdir()
    build_env = os.environ.copy()
    if subprocess.run(
        ["git", "--no-lazy-fetch", "--version"], capture_output=True,
    ).returncode != 0:
        shim = tmp_path / "git-shim"
        shim.mkdir()
        wrapper = shim / "git"
        wrapper.write_text(
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            "args = [arg for arg in sys.argv[1:] if arg != '--no-lazy-fetch']\n"
            "os.execv('/usr/bin/git', ['git', *args])\n",
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
        build_env["PATH"] = str(shim) + os.pathsep + build_env.get("PATH", "")
    if subprocess.run(
        [sys.executable, "-m", "build", "--version"], capture_output=True,
    ).returncode != 0:
        pytest.skip("python -m build is required to produce the wheel")
    subprocess.check_call(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(dist)],
        cwd=REPO,
        env=build_env,
    )
    wheel = next(dist.glob("*.whl"))
    wheel_env = tmp_path / "wheel-env"
    venv.EnvBuilder(with_pip=True).create(wheel_env)
    pip = wheel_env / "bin" / "pip"
    python = wheel_env / "bin" / "python"
    subprocess.check_call([str(pip), "install", str(wheel)], stdout=subprocess.DEVNULL)
    wheel_registration = subprocess.check_output(
        [str(python), "-I", "-c", script],
        text=True,
    ).strip()
    assert wheel_registration == source_registration
