"""Device-free tests for the MiniMax-H3 T2VA runtime entry."""

import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from inferrsi.benchmark.registry import task_resources

NAME = "minimax-h3-t2va"
TASK = Path(str(task_resources(NAME)))


def load_benchmark():
    """Load benchmark.py with only this task on sys.path for the sibling optimization import."""
    saved_optimization = sys.modules.pop("optimization", None)
    saved_path = list(sys.path)
    sys.path.insert(0, str(TASK))
    try:
        spec = importlib.util.spec_from_file_location(
            "minimax_h3_t2va_runtime_benchmark", TASK / "benchmark.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("optimization", None)
        if saved_optimization is not None:
            sys.modules["optimization"] = saved_optimization


@pytest.fixture
def bench():
    return load_benchmark()


@pytest.fixture
def acl(monkeypatch, bench):
    import ctypes

    class Runtime:
        physical = [4, 5, 6, 7]

        def aclrtGetDeviceCount(self, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32))[0] = len(self.physical)
            return 0

        def aclrtGetPhyDevIdByLogicDevId(self, index, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = self.physical[index]
            return 0

    runtime = Runtime()
    monkeypatch.setattr(ctypes, "CDLL", lambda name: runtime)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    return runtime


def test_ascend_logical_lease_is_not_the_physical_card_identity(bench, acl):
    assert bench.device_uuids() == ["npu:4", "npu:5", "npu:6", "npu:7"]
    acl.physical = [4, 5, 7, 6]
    assert bench.device_uuids() == ["npu:4", "npu:5", "npu:7", "npu:6"]
    acl.physical = [4, 5, 6, 6]
    with pytest.raises(bench.InfrastructureError, match="unique"):
        bench.device_uuids()
    acl.physical = [4, 5, 6]
    with pytest.raises(bench.InfrastructureError, match="count"):
        bench.device_uuids()


def test_device_lease_requires_an_explicit_ordered_four(monkeypatch, bench, acl):
    acl.physical = [3, 1, 0, 2]
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(bench.InfrastructureError):
        bench.device_uuids()

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,1,0,2")
    assert bench.device_uuids() == ["npu:3", "npu:1", "npu:0", "npu:2"]

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,0,1,2")
    with pytest.raises(bench.InfrastructureError):
        bench.device_uuids()

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2")
    with pytest.raises(bench.InfrastructureError):
        bench.device_uuids()

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    with pytest.raises(bench.InfrastructureError):
        bench.device_uuids()


def test_cuda_indices_map_in_assigned_order_not_all_cards(monkeypatch, bench):
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0,3,1")

    uuids = {str(index): f"GPU-{index:08x}-0000-4000-8000-000000000000"
             for index in range(5)}

    def fake_run(argv, **kwargs):
        assert argv[0] == "nvidia-smi"
        output = "\n".join(f"{index}, {value}" for index, value in sorted(uuids.items()))
        return types.SimpleNamespace(returncode=0, stdout=output + "\n", stderr="")

    monkeypatch.setattr(bench.shutil, "which", lambda name: "/usr/bin/nvidia-smi"
                        if name == "nvidia-smi" else None)
    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    assert bench.device_uuids() == [uuids["2"], uuids["0"], uuids["3"], uuids["1"]]


def test_host_and_runtime_identity_do_not_expose_the_raw_hostname(monkeypatch, bench):
    monkeypatch.setenv("H3_HOST_ID", "host-a")
    assert bench.host_name() == "host-a"
    monkeypatch.delenv("H3_HOST_ID")
    monkeypatch.setattr(bench.os, "uname",
                        lambda: types.SimpleNamespace(nodename="secret-node-name"))
    host = bench.host_name()
    assert host.startswith("host-sha256:") and "secret-node-name" not in host

    monkeypatch.setenv("H3_RUNTIME_ID", "sha256:image-id")
    assert bench.runtime_id() == "sha256:image-id"
    monkeypatch.delenv("H3_RUNTIME_ID")

    class Dist:
        def __init__(self, name, version):
            self.metadata = {"Name": name}
            self.version = version

    monkeypatch.setattr(bench.metadata, "distributions",
                        lambda: [Dist("torch", "2.6.0"), Dist("torch_npu", "2.6.0")])
    first = bench.runtime_id()
    assert first.startswith("native:") and first == bench.runtime_id()
    monkeypatch.setattr(bench.metadata, "distributions",
                        lambda: [Dist("torch", "2.7.0"), Dist("torch_npu", "2.6.0")])
    assert bench.runtime_id() != first


def test_model_revision_verifies_pinned_assets_every_time(tmp_path, monkeypatch, bench):
    root = tmp_path / "model"
    weights = root / "FL2VA" / "transformer" / "model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"first-weight-bytes")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    monkeypatch.setitem(bench.SPEC, "model_sha256", {"FL2VA/transformer/model.safetensors": digest})
    monkeypatch.setitem(bench.SPEC, "model_revision", "12253298adb81e36757eabebb81d2ba1c0cc70cc")
    assert bench.model_revision(root) == "12253298adb81e36757eabebb81d2ba1c0cc70cc"

    weights.write_bytes(b"second-weight-bytes")
    with pytest.raises(bench.InfrastructureError):
        bench.model_revision(root)
    weights.unlink()
    with pytest.raises(bench.InfrastructureError):
        bench.model_revision(root)


def test_serve_argv_merges_backend_defaults_and_flags(tmp_path, bench):
    root = tmp_path / "model"
    (root / "FL2VA").mkdir(parents=True)
    engine = tmp_path / "engine"
    engine.mkdir()
    argv, args = bench.serve_argv(sys.executable, engine, root, 19700, overrides={},
                                  backend="ascend")
    assert str(root / "FL2VA") in argv
    assert "--enforce-eager" in argv and "--vae-use-tiling" in argv
    index = argv.index("--enforce-eager")
    assert index == len(argv) - 1 or argv[index + 1].startswith("--")
    assert json.loads(argv[argv.index("--cache-config") + 1])["minimax_h3_adaln_cache"] is True
    assert argv[argv.index("--diffusion-attention-backend") + 1] == "FLASH_ATTN"
    assert args["num-gpus"] == "4"

    argv, args = bench.serve_argv(
        sys.executable, engine, root, 19700,
        overrides={"enforce-eager": False, "vae-parallel-mode": "batch"},
        backend="cuda")
    assert "--enforce-eager" not in argv and args["vae-parallel-mode"] == "batch"
    with pytest.raises(bench.ServeOverrideError, match="num-gpus"):
        bench.serve_argv(sys.executable, engine, root, 19700,
                         overrides={"num-gpus": "1"}, backend="ascend")


def test_server_environment_preserves_pythonpath_and_short_ipc(tmp_path, monkeypatch, bench):
    monkeypatch.setenv("PYTHONPATH", "/opt/deps:/usr/lib/python")
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    monkeypatch.delenv("VLLM_RPC_BASE_PATH", raising=False)
    engine = tmp_path / "engine"
    ipc = tmp_path / "h3-short"
    ipc.mkdir()
    env = bench.server_environment(engine, tmp_path / "logs" / "server.log", "ascend", ipc)
    assert env["PYTHONPATH"].split(os.pathsep) == [str(engine), "/opt/deps", "/usr/lib/python"]
    assert env["TMPDIR"] == str(ipc) and env["VLLM_RPC_BASE_PATH"] == str(ipc)
    assert env["MINDIE_SD_FA_TYPE"] == "ascend_laser_attention"
    assert "HCCL_NPU_SOCKET_PORT_RANGE" not in env

    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    cuda_env = bench.server_environment(engine, tmp_path / "logs" / "server.log", "cuda", ipc)
    assert "MINDIE_SD_FA_TYPE" not in cuda_env


def test_short_ipc_root_is_short(tmp_path, bench):
    root = bench._short_ipc_root()
    try:
        assert len(str(root)) < 64
        assert root.parent in (Path("/tmp"), Path("/private/tmp"))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_old_listener_blocks_server_start(tmp_path, bench):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        with pytest.raises(bench.InfrastructureError):
            bench.require_free_port(port)
        with pytest.raises(bench.InfrastructureError):
            bench.start_server(sys.executable, tmp_path / "engine", tmp_path / "model", port,
                               tmp_path / "logs" / "server.log", timeout_s=5, overrides={},
                               backend="ascend", devices=["npu:0", "npu:1", "npu:2", "npu:3"])
        assert not (tmp_path / "logs" / "server.log").exists()
    finally:
        listener.close()
    bench.require_free_port(port)


def test_port_reusable_immediately_after_reference_shutdown(bench):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        address = listener.getsockname()
        with socket.create_connection(address) as client:
            conn, _ = listener.accept()
            conn.close()
            assert client.recv(1) == b""
    bench.require_free_port(address[1])


def test_stop_server_kills_the_group_and_removes_ipc(tmp_path, bench):
    if os.name != "posix":
        pytest.skip("process groups are POSIX-only")
    ipc = tmp_path / "h3-ipc"
    ipc.mkdir()
    script = ("import subprocess, sys, time;"
              "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
              "time.sleep(60)")
    proc = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
    proc._h3_pgid = proc.pid
    proc._h3_ipc_root = ipc
    time.sleep(0.5)
    bench.stop_server(proc)
    assert proc.poll() is not None
    assert not ipc.exists()
    with pytest.raises(ProcessLookupError):
        os.killpg(proc.pid, 0)


def test_start_server_readiness_interrupt_cleans_up(tmp_path, monkeypatch, bench):
    monkeypatch.setattr(bench, "require_free_port", lambda port: None)
    monkeypatch.setattr(bench, "_short_ipc_root", lambda: tmp_path / "h3-ipc-short")
    (tmp_path / "h3-ipc-short").mkdir()
    engine = tmp_path / "engine"
    engine.mkdir()
    calls = []

    class FakeProc:
        pid = 12345

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(bench, "server_environment", lambda *args: {})
    monkeypatch.setattr(bench, "verify_engine_import", lambda *args: None)
    monkeypatch.setattr(bench, "serve_argv", lambda *args, **kwargs: (["sleep"], {}))
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *args, **kwargs: FakeProc())

    def fake_stop(proc):
        calls.append(proc)
        shutil.rmtree(tmp_path / "h3-ipc-short", ignore_errors=True)

    monkeypatch.setattr(bench, "stop_server", fake_stop)
    monkeypatch.setattr(bench.time, "sleep",
                        lambda seconds: (_ for _ in ()).throw(KeyboardInterrupt()))

    with pytest.raises(KeyboardInterrupt):
        bench.start_server(sys.executable, engine, tmp_path / "model", 19700,
                           tmp_path / "logs" / "server.log", timeout_s=5,
                           overrides={}, backend="ascend", devices=["npu:0", "npu:1",
                                                                    "npu:2", "npu:3"])
    assert len(calls) == 1
    assert not (tmp_path / "h3-ipc-short").exists()


def test_http_transport_failures_are_infrastructure_errors(tmp_path, monkeypatch, bench):
    spec = bench.SPEC["scenarios"][0]
    monkeypatch.setattr(bench.subprocess, "run", lambda *args, **kwargs: types.SimpleNamespace(
        returncode=28, stdout="", stderr="curl: operation timed out"))
    with pytest.raises(bench.InfrastructureError):
        bench.run_request(19700, tmp_path / "out.mp4", spec)

    monkeypatch.setattr(bench.subprocess, "run", lambda *args, **kwargs: types.SimpleNamespace(
        returncode=0, stdout="", stderr=""))
    with pytest.raises(bench.InfrastructureError):
        bench.run_request(19700, tmp_path / "out.mp4", spec)

    monkeypatch.setattr(bench.subprocess, "run", lambda *args, **kwargs: types.SimpleNamespace(
        returncode=0, stdout="__HTTP_CODE__:500\n", stderr=""))
    record = bench.run_request(19700, tmp_path / "err.mp4", spec)
    assert record["http_code"] == 500 and record["mp4"]["valid_decode"] is False


def test_ffmpeg_failures_are_infrastructure_not_candidate_quality(monkeypatch, bench):
    monkeypatch.setattr(bench, "_media_run", lambda *args: types.SimpleNamespace(
        returncode=1, stderr=b"boom", stdout=b""))
    with pytest.raises(bench.InfrastructureError):
        bench.ffmpeg_metric("a.mp4", "b.mp4", "psnr", bench.PSNR_RE)
    with pytest.raises(bench.InfrastructureError):
        bench.require_media_tools()

    monkeypatch.setattr(bench, "_media_run", lambda *args: types.SimpleNamespace(
        returncode=0, stderr=b"no score here", stdout=b""))
    with pytest.raises(bench.InfrastructureError):
        bench.ffmpeg_metric("a.mp4", "b.mp4", "ssim", bench.SSIM_RE)

    monkeypatch.setattr(bench, "_media_run", lambda *args: types.SimpleNamespace(
        returncode=0, stderr=b"average:inf", stdout=b""))
    assert bench.ffmpeg_metric("a.mp4", "b.mp4", "psnr", bench.PSNR_RE) == "inf"


def test_require_media_tools_rejects_missing_metric_filters(monkeypatch, bench):
    monkeypatch.setattr(bench.shutil, "which", lambda name: f"/usr/bin/{name}")
    outputs = {
        ("ffprobe", "-version"): types.SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
        ("ffmpeg", "-hide_banner", "-filters"): types.SimpleNamespace(
            returncode=0, stdout=b" TS ssim  VV->V  compare", stderr=b""),
    }
    monkeypatch.setattr(bench, "_media_run", lambda argv, timeout, desc: outputs[tuple(argv)])
    with pytest.raises(bench.InfrastructureError):
        bench.require_media_tools()
    outputs[("ffmpeg", "-hide_banner", "-filters")] = types.SimpleNamespace(
        returncode=0, stdout=b" TS psnr VV->V x\n TS ssim VV->V y", stderr=b"")
    outputs[("ffmpeg", "-hide_banner", "-encoders")] = types.SimpleNamespace(
        returncode=0, stdout=b" A.. pcm_s16le", stderr=b"")
    with pytest.raises(bench.InfrastructureError, match="pcm_f64le"):
        bench.require_media_tools()
    outputs[("ffmpeg", "-hide_banner", "-encoders")].stdout = b" A.. pcm_f64le"
    bench.require_media_tools()


def _media(sha, *, layout=None, audio=None):
    layout = layout or {"width": 64, "height": 64, "fps": "24", "frames": 10,
                        "sample_rate": 32000, "channels": 2, "channel_layout": "stereo"}
    audio = audio or {"channels": 2, "sample_rate": 32000, "layout": "stereo",
                      "samples": 100, "complete": True}
    return {"exists": True, "size_bytes": 10, "valid_decode": True, "streams": [],
            "has_video": True, "has_audio": True, "error": None,
            "audio_sha256": sha, "audio": audio, "layout": layout}


def _quality_harness(monkeypatch, tmp_path, bench, *, second_sha=None, invalid_second=False):
    reference_sha = "a" * 64
    reference_doc = {
        "layouts": {name: _media(reference_sha)["layout"] for name in bench.scenario_ids()},
        "audio_sha256": {name: reference_sha for name in bench.scenario_ids()},
        "reference_videos": {name: f"reference/{name}_run1.mp4" for name in bench.scenario_ids()},
    }
    reference_dir = tmp_path / "reference"
    for name in bench.scenario_ids():
        path = reference_dir / "reference" / f"{name}_run1.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"reference")
    output = tmp_path / "out"

    monkeypatch.setattr(bench, "start_server",
                        lambda *args, **kwargs: (object(), {}))
    monkeypatch.setattr(bench, "stop_server", lambda proc: None)
    monkeypatch.setattr(bench, "probe_mp4", lambda path: _media(reference_sha))

    def fake_once(name, port, out_dir, tag, timeout=3600):
        if invalid_second and tag == "quality2" and name == "50step":
            return {"e2e_s": 1.0, "rc": 0, "http_code": 200, "stderr": "",
                    "mp4": {"exists": True, "valid_decode": False}}
        sha = second_sha if second_sha and tag == "quality2" else reference_sha
        return {"e2e_s": 1.0, "rc": 0, "http_code": 200, "stderr": "",
                "mp4": _media(sha)}

    monkeypatch.setattr(bench, "run_scenario_once", fake_once)

    def fake_metric(reference, candidate, filter_name, pattern):
        if filter_name == "ssim":
            return 0.995
        return "inf"

    monkeypatch.setattr(bench, "ffmpeg_metric", fake_metric)
    return reference_doc, reference_dir, output


def test_quality_check_uses_inf_strings_and_shared_reasons(tmp_path, monkeypatch, bench):
    reference_doc, reference_dir, output = _quality_harness(monkeypatch, tmp_path, bench)
    document = bench.quality_check(output, tmp_path / "engine", tmp_path / "model", 19701,
                                   "strict", reference_doc, reference_dir, 10, sys.executable,
                                   backend="ascend", devices=["npu:0", "npu:1", "npu:2", "npu:3"])
    assert document["passed"] is True
    for entry in document["scenarios"].values():
        assert entry["determinism_psnr_db"] == "inf" and entry["psnr_db"] == "inf"
        assert entry["reasons"] == [] and entry["passed"] is True
    json.dumps(document, allow_nan=False)


def test_quality_audio_mismatch_is_a_quality_reason(tmp_path, monkeypatch, bench):
    reference_doc, reference_dir, output = _quality_harness(
        monkeypatch, tmp_path, bench, second_sha="b" * 64)
    document = bench.quality_check(output, tmp_path / "engine", tmp_path / "model", 19701,
                                   "strict", reference_doc, reference_dir, 10, sys.executable,
                                   backend="ascend", devices=["npu:0", "npu:1", "npu:2", "npu:3"])
    entry = document["scenarios"]["8step"]
    assert entry["passed"] is False and entry["reasons"] == ["audio_mismatch"]
    raw = json.loads((output / "raw" / "8step_quality2.json").read_bytes())
    assert raw["runs"][0]["mp4"]["valid_decode"] is True
    assert raw["runs"][0]["mp4"]["audio_sha256"] == "b" * 64
    assert document["passed"] is False


def test_second_quality_invalid_output_is_candidate_failure_not_infrastructure(
        tmp_path, monkeypatch, bench):
    reference_doc, reference_dir, output = _quality_harness(
        monkeypatch, tmp_path, bench, invalid_second=True)
    document = bench.quality_check(output, tmp_path / "engine", tmp_path / "model", 19701,
                                   "strict", reference_doc, reference_dir, 10, sys.executable,
                                   backend="ascend", devices=["npu:0", "npu:1", "npu:2", "npu:3"])
    entry = document["scenarios"]["50step"]
    assert entry["failure"] == "candidate_failure"
    assert entry["passed"] is False and entry["reasons"] == ["invalid_output"]
    first = json.loads((output / "raw" / "50step_quality1.json").read_bytes())
    second = json.loads((output / "raw" / "50step_quality2.json").read_bytes())
    assert first["runs"][0]["mp4"]["valid_decode"] is True
    assert second["runs"][0]["mp4"]["valid_decode"] is False


def test_run_reference_clones_the_pinned_revision_once(tmp_path, monkeypatch, bench):
    repo = tmp_path / "repo"
    repo.mkdir()
    model = tmp_path / "model"
    model.mkdir()
    output = tmp_path / "out"
    identity = {"host": "h", "runtime_id": "r", "workload_sha256": "w",
                "model_revision": bench.SPEC["model_revision"],
                "devices": ["npu:0", "npu:1", "npu:2", "npu:3"]}
    monkeypatch.setattr(bench, "require_media_tools", lambda: None)
    monkeypatch.setattr(bench, "_git_output", lambda *args: (0, ""))
    monkeypatch.setattr(bench, "reference_identity", lambda root: dict(identity))
    seen = {}

    def fake_checkout(repo_path, commit, patch, engine):
        seen["commit"] = commit
        seen["patch"] = patch
        engine.mkdir(parents=True)
        return engine

    monkeypatch.setattr(bench, "checkout_engine", fake_checkout)
    monkeypatch.setattr(bench, "serve_overrides", lambda engine: {})
    monkeypatch.setattr(bench, "start_server",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            bench.ServiceStartError("early exit")))
    args = types.SimpleNamespace(repo=repo, model=model, output_dir=output, port=19700,
                                 health_timeout=10, python=sys.executable)
    with pytest.raises(SystemExit):
        bench.run_reference(args)
    assert seen == {"commit": bench.SPEC["revision"], "patch": b""}


def test_real_ffmpeg_decodes_audio_and_video(tmp_path, bench):
    if os.name != "posix" or shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe are required")
    try:
        bench.require_media_tools()
    except bench.InfrastructureError:
        pytest.skip("ffmpeg lacks psnr/ssim filters")
    output = tmp_path / "sample.mp4"
    made = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", "testsrc2=size=64x64:rate=10:duration=0.5", "-f", "lavfi",
         "-i", "sine=frequency=440:sample_rate=16000:duration=0.5",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(output)],
        capture_output=True)
    if made.returncode != 0:
        pytest.skip("ffmpeg cannot synthesize a small test clip")
    first = bench.probe_mp4(output)
    assert first["valid_decode"] is True and first["has_audio"] is True
    assert first["audio"]["complete"] is True and first["audio"]["channels"] == 1
    assert len(first["audio_sha256"]) == 64
    assert first["layout"]["fps"] == "10" and first["layout"]["frames"] > 0
    second = bench.probe_mp4(output)
    assert second["audio_sha256"] == first["audio_sha256"]
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    assert bench.probe_mp4(broken)["valid_decode"] is False
