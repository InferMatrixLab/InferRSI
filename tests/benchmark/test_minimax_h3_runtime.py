"""Device-free tests for the MiniMax-H3 T2VA runtime entry."""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.benchmark.engineering_task_support import load_task_module


@pytest.fixture
def bench(monkeypatch):
    name = "minimax-h3-t2va"
    monkeypatch.setitem(sys.modules, "optimization", load_task_module(name, "optimization"))
    return load_task_module(name, "benchmark")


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
    acl.physical = [3, 1, 0, 2]
    assert bench.device_uuids() == ["npu:3", "npu:1", "npu:0", "npu:2"]
    acl.physical = [4, 5, 6, 6]
    with pytest.raises(bench.InfrastructureError, match="unique"):
        bench.device_uuids()
    acl.physical = [4, 5, 6]
    with pytest.raises(bench.InfrastructureError, match="count"):
        bench.device_uuids()


@pytest.mark.parametrize("rc,output", [(7, None), (7, 4), (7, 3), (-7, None)])
def test_failed_acl_count_ignores_output(monkeypatch, bench, acl, rc, output):
    import ctypes

    class UnreadableCount(ctypes.c_uint32):
        @property
        def value(self):
            pytest.fail("a failed ACL query has no valid count")

    def fail(ptr):
        if output is not None:
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32))[0] = output
        return rc

    monkeypatch.setattr(ctypes, "c_uint32", UnreadableCount)
    acl.aclrtGetDeviceCount = fail
    acl.aclrtGetPhyDevIdByLogicDevId = Mock()
    with pytest.raises(bench.InfrastructureError) as exc:
        bench.device_uuids()
    assert str(exc.value) == f"aclrtGetDeviceCount failed with return code {rc}"
    acl.aclrtGetPhyDevIdByLogicDevId.assert_not_called()


@pytest.mark.parametrize("observed", [3, 8, 0])
def test_unexpected_acl_count_stops_before_mapping(bench, acl, observed):
    acl.physical = list(range(observed))
    acl.aclrtGetPhyDevIdByLogicDevId = Mock()
    with pytest.raises(bench.InfrastructureError) as exc:
        bench.device_uuids()
    assert str(exc.value) == f"ACL device count mismatch: expected 4, observed {observed}"
    acl.aclrtGetPhyDevIdByLogicDevId.assert_not_called()


@pytest.mark.parametrize("missing", ["library", "symbol"])
def test_unavailable_acl_count_requires_runtime(monkeypatch, bench, acl, missing):
    import ctypes

    loader = Mock(side_effect=OSError) if missing == "library" else Mock(return_value=object())
    monkeypatch.setattr(ctypes, "CDLL", loader)
    with pytest.raises(bench.InfrastructureError, match="requires the ACL runtime"):
        bench.device_uuids()


@pytest.mark.parametrize("npu,cuda", [("", ""), ("0,0,1,2", ""), ("0,1,2", ""),
                                     ("0,1,2,3", "0,1,2,3")])
def test_invalid_leases(monkeypatch, bench, acl, npu, cuda):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", npu)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cuda)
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

    package = types.SimpleNamespace(name="torch_npu", version="2.6.0")
    monkeypatch.setattr(bench.metadata, "distributions", lambda: [package])
    first = bench.runtime_id()
    assert first.startswith("native:") and first == bench.runtime_id()
    package.version = "2.7.0"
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
    with pytest.raises(bench.PatchError, match="num-gpus"):
        bench.serve_argv(sys.executable, engine, root, 19700,
                         overrides={"num-gpus": "1"}, backend="ascend")


def test_server_environment_preserves_pythonpath_and_short_ipc(tmp_path, monkeypatch, bench):
    monkeypatch.setenv("PYTHONPATH", "/opt/deps:/usr/lib/python")
    monkeypatch.setenv("HCCL_DETERMINISTIC", "false")
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    cache_path = tmp_path / "ascend-cache"
    monkeypatch.setenv("ASCEND_CACHE_PATH", str(cache_path))
    monkeypatch.delenv("VLLM_RPC_BASE_PATH", raising=False)
    engine = tmp_path / "engine"
    ipc = tmp_path / "h3-short"
    ipc.mkdir()
    env = bench.server_environment(engine, tmp_path / "logs" / "server.log", "ascend", ipc)
    assert env["PYTHONPATH"].split(os.pathsep) == [str(engine), "/opt/deps", "/usr/lib/python"]
    assert env["TMPDIR"] == str(ipc) and env["VLLM_RPC_BASE_PATH"] == str(ipc)
    assert env["MINDIE_SD_FA_TYPE"] == "ascend_laser_attention"
    assert env["HCCL_DETERMINISTIC"] == "true"
    assert env["ASCEND_CACHE_PATH"] == str(cache_path) and cache_path.is_dir()
    assert "HCCL_NPU_SOCKET_PORT_RANGE" not in env

    cuda_env = bench.server_environment(engine, tmp_path / "logs" / "server.log", "cuda", ipc)
    assert cuda_env["HCCL_DETERMINISTIC"] == os.environ["HCCL_DETERMINISTIC"] == "false"
    assert "MINDIE_SD_FA_TYPE" not in cuda_env


def test_server_environment_fails_closed_when_ascend_cache_is_unwritable(
        tmp_path, monkeypatch, bench):
    cache_path = tmp_path / "ascend-cache"
    monkeypatch.setenv("ASCEND_CACHE_PATH", str(cache_path))

    def reject_write(*args, **kwargs):
        raise OSError("read-only cache")

    monkeypatch.setattr(bench.tempfile, "NamedTemporaryFile", reject_write)
    with pytest.raises(bench.InfrastructureError, match="ASCEND_CACHE_PATH is not writable"):
        bench.server_environment(tmp_path / "engine", tmp_path / "logs" / "server.log",
                                 "ascend", tmp_path / "h3-short")


def test_server_environment_resolves_relative_cache_for_child_cwd(tmp_path, monkeypatch, bench):
    parent = tmp_path / "parent"
    child = tmp_path / "child"
    parent.mkdir()
    child.mkdir()
    monkeypatch.chdir(parent)
    monkeypatch.setenv("ASCEND_CACHE_PATH", "relative-cache")

    env = bench.server_environment(child, child / "logs" / "server.log", "ascend",
                                   tmp_path / "h3-short")
    expected = (parent / "relative-cache").resolve()
    assert env["ASCEND_CACHE_PATH"] == str(expected)
    assert expected.is_dir()
    assert not (child / "relative-cache").exists()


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
                               backend="ascend")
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
    proc._h3_ipc_root = ipc
    time.sleep(0.5)
    bench.stop_server(proc)
    assert proc.poll() is not None
    assert not ipc.exists()
    with pytest.raises(ProcessLookupError):
        os.killpg(proc.pid, 0)


@pytest.mark.parametrize("interrupt", ["log", "_launch_listener", "request", "cleanup_failure"])
def test_start_server_readiness_interrupt_cleans_up(tmp_path, monkeypatch, bench, interrupt):
    monkeypatch.setattr(bench, "signal", types.SimpleNamespace(SIGTERM=15, SIGKILL=9))
    monkeypatch.setattr(bench, "_PROC", tmp_path)
    monkeypatch.setattr(bench, "require_free_port", lambda port: None)
    monkeypatch.setattr(bench, "_short_ipc_root", lambda: tmp_path / "h3-ipc-short")
    (tmp_path / "h3-ipc-short").mkdir()
    engine = tmp_path / "engine"
    engine.mkdir()
    proc = types.SimpleNamespace(pid=12345, poll=lambda: None)
    monkeypatch.setattr(bench, "verify_engine_import", lambda *args: None)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *args, **kwargs: proc)
    monkeypatch.setattr(bench, "_launch_listener", Mock(return_value=123))
    if interrupt in ("log", "cleanup_failure"):
        def interrupt_pid_log(message):
            if message.startswith("server pid"):
                raise KeyboardInterrupt

        monkeypatch.setattr(bench, "log", interrupt_pid_log)
    else:
        target = bench.http.client.HTTPConnection if interrupt == "request" else bench
        monkeypatch.setattr(target, interrupt, Mock(side_effect=KeyboardInterrupt))
    kill = Mock()
    monkeypatch.setattr(bench.os, "killpg", kill, raising=False)
    monkeypatch.setattr(bench, "_wait_group", lambda *args: interrupt != "cleanup_failure")
    with pytest.raises(KeyboardInterrupt) as exc:
        bench.start_server(sys.executable, engine, tmp_path / "model", 19700,
                           tmp_path / "logs" / "server.log", overrides={}, backend="ascend")
    if interrupt == "cleanup_failure":
        assert isinstance(exc.value.__cause__, bench.InfrastructureError)
        assert (tmp_path / "h3-ipc-short").is_dir()
        return
    kill.assert_called_once_with(proc.pid, bench.signal.SIGTERM)
    assert not (tmp_path / "h3-ipc-short").exists()


def test_service_start_requires_listener_evidence(tmp_path, bench, monkeypatch):
    monkeypatch.setattr(bench, "_PROC", None)
    monkeypatch.setattr(bench, "require_free_port", lambda port: None)
    with pytest.raises(bench.InfrastructureError, match="procfs"):
        bench.start_server(sys.executable, tmp_path, tmp_path, 19700, tmp_path / "log",
                           backend="ascend", overrides={})
    assert not (tmp_path / "log").exists()


def test_listener_requires_one_socket_on_the_requested_endpoint(tmp_path, bench, monkeypatch):
    monkeypatch.setattr(bench, "_PROC", tmp_path)
    net = tmp_path / "net"
    net.mkdir()
    with pytest.raises(bench.InfrastructureError, match="cannot verify"):
        bench._launch_listener(123, 19700)

    def row(host, inode, state="0A"):
        return f"0: {host}:{19700:04X} unused {state} 0 0 0 0 0 {inode}\n"

    loopback = f"{socket.htonl(0x7f000001):08X}"
    other = f"{socket.htonl(0x7f000002):08X}"
    rows = "header\n" + row(other, 42) + row(loopback, 43, "01")
    (net / "tcp").write_text(rows)
    assert bench._launch_listener(123, 19700) is None
    holds = Mock(return_value=True)
    monkeypatch.setattr(bench, "_group_holds", holds)
    rows += row(loopback, 44)
    (net / "tcp").write_text(rows)
    assert bench._launch_listener(123, 19700) == 44
    holds.assert_called_once_with(123, 44)
    (net / "tcp").write_text(rows + row("00000000", 45))
    with pytest.raises(bench.InfrastructureError, match="ambiguous"):
        bench._launch_listener(123, 19700)
    (net / "tcp").write_text(rows)
    (net / "tcp6").write_text("header\n" + row("0" * 32, 46))
    with pytest.raises(bench.InfrastructureError, match="ambiguous"):
        bench._launch_listener(123, 19700)
    (net / "tcp").write_text("header\n")
    with pytest.raises(bench.InfrastructureError, match="ambiguous"):
        bench._launch_listener(123, 19700)


@pytest.mark.parametrize("change", ["closed", "replaced", "leader_exit", "during_log"])
def test_health_response_cannot_outlive_listener_or_leader(bench, monkeypatch, change):
    proc = types.SimpleNamespace(pid=123, returncode=None)
    proc.poll = lambda: proc.returncode
    listener = Mock(return_value=44)
    monkeypatch.setattr(bench, "_launch_listener", listener)

    def healthy(port):
        if change == "leader_exit":
            proc.returncode = 0
        if change in ("closed", "replaced"):
            listener.return_value = None if change == "closed" else 45
        return True

    def log(message):
        if change == "during_log":
            listener.return_value = 45

    monkeypatch.setattr(bench, "log", log)
    monkeypatch.setattr(bench, "_healthy", healthy)
    if change == "leader_exit":
        with pytest.raises(bench.ServiceStartError, match="exited early with 0"):
            bench._wait_ready(proc, 19700, "log", 5)
    else:
        with pytest.raises(bench.InfrastructureError, match="listener changed"):
            bench._wait_ready(proc, 19700, "log", 5)


def test_startup_polls_until_owned_and_healthy_or_timeout(bench, monkeypatch):
    proc = types.SimpleNamespace(pid=123, poll=lambda: None)
    monkeypatch.setattr(bench, "log", lambda message: None)
    clock = Mock()
    clock.monotonic.side_effect = lambda: 3 * clock.sleep.call_count
    monkeypatch.setattr(bench, "time", clock)
    monkeypatch.setattr(bench, "_launch_listener", Mock(side_effect=[None, 44, 44, 44, 44]))
    health = Mock(side_effect=[False, True])
    monkeypatch.setattr(bench, "_healthy", health)
    bench._wait_ready(proc, 19700, "log", 9)
    assert health.call_count == clock.sleep.call_count == 2
    monkeypatch.setattr(bench, "_launch_listener", Mock(return_value=None))
    with pytest.raises(bench.ServiceStartError, match="health timeout"):
        bench._wait_ready(proc, 19700, "log", 3)
    assert health.call_count == 2


@pytest.mark.parametrize("rc,stdout", [(28, ""), (0, ""), (0, "__HTTP_CODE__:500\n")])
def test_http_errors(tmp_path, monkeypatch, bench, rc, stdout):
    response = subprocess.CompletedProcess([], rc, stdout, "")
    monkeypatch.setattr(bench.subprocess, "run", Mock(return_value=response))
    args = (19700, tmp_path / "out.mp4", bench.SCENARIOS["8step"])
    if not stdout:
        with pytest.raises(bench.InfrastructureError):
            bench.run_request(*args)
    else:
        args[1].write_bytes(b"server error")
        record = bench.run_request(*args)
        assert record["mp4_sha256"] == hashlib.sha256(b"server error").hexdigest()
        assert record["http_code"] == 500 and not record["mp4"]["valid_decode"]


@pytest.fixture
def media_tools():
    return load_task_module("minimax-h3-t2va", "optimization")


@pytest.mark.parametrize("rc,stderr,metric", [
    (1, b"boom", "psnr"), (0, b"no score", "ssim"), (0, b"average:inf", "psnr")])
def test_ffmpeg_metric_errors(monkeypatch, media_tools, rc, stderr, metric):
    response = subprocess.CompletedProcess([], rc, b"", stderr)
    monkeypatch.setattr(media_tools, "_media_run", Mock(return_value=response))
    pattern = media_tools.PSNR_RE if metric == "psnr" else media_tools.SSIM_RE
    args = ("a.mp4", "b.mp4", metric, pattern)
    if stderr == b"average:inf":
        assert media_tools.ffmpeg_metric(*args) == "inf"
    else:
        with pytest.raises(media_tools.InfrastructureError):
            media_tools.ffmpeg_metric(*args)
    if rc:
        with pytest.raises(media_tools.InfrastructureError):
            media_tools.require_media_tools()


@pytest.mark.parametrize("missing", [b"psnr", b"ssim", b"pcm_f64le", None])
def test_media_tools_require_both_filters_and_pcm_encoder(monkeypatch, media_tools, missing):
    outputs = {"-version": b"", "-filters": b" TS psnr VV->V x\n TS ssim VV->V y",
               "-encoders": b" A.. pcm_f64le"}

    def media(argv, *_):
        listing = outputs[argv[-1]]
        return subprocess.CompletedProcess(argv, 0, listing.replace(missing or b"-", b""), b"")

    monkeypatch.setattr(media_tools.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(media_tools, "_media_run", media)
    if missing:
        with pytest.raises(media_tools.InfrastructureError, match=missing.decode()):
            media_tools.require_media_tools()
    else:
        media_tools.require_media_tools()


def _media(sha, *, layout=None, audio=None):
    layout = layout or {"width": 64, "height": 64, "fps": "24", "frames": 10,
                        "sample_rate": 32000, "channels": 2, "channel_layout": "stereo"}
    audio = audio or {"channels": 2, "sample_rate": 32000, "layout": "stereo",
                      "samples": 100, "complete": True}
    return {"exists": True, "size_bytes": 10, "valid_decode": True, "streams": [],
            "has_video": True, "has_audio": True, "error": None,
            "audio_sha256": sha, "audio": audio, "layout": layout}


@pytest.mark.parametrize("damage,expected", [
    (None, []), ("audio", ["audio_mismatch"]), ("second", ["invalid_output"]),
    ("layout", ["invalid_output"]), ("first", ["invalid_output"])])
def test_quality_repeats(tmp_path, monkeypatch, bench, damage, expected):
    digest = "a" * 64
    names = bench.SCENARIOS
    ref = {"layouts": {n: _media(digest)["layout"] for n in names},
           "audio_sha256": dict.fromkeys(names, digest),
           "reference_videos": {n: f"reference/{n}.mp4" for n in names}}

    def request(port, path, spec):
        second = path.name.startswith("quality2")
        media = _media("b" * 64 if second and damage == "audio" else digest)
        if damage == "layout" and second:
            media["layout"]["frames"] -= 1
        if damage == ("second" if second else "first"):
            media["valid_decode"] = False
        return {"rc": 0, "http_code": 200, "mp4": media}

    monkeypatch.setattr(sys.modules["optimization"], "probe_mp4", lambda path: _media(digest))
    monkeypatch.setattr(bench, "run_request", request)
    monkeypatch.setattr(sys.modules["optimization"], "ffmpeg_metric",
                        lambda a, b, name, pattern: "inf" if name == "psnr" else 0.995)
    doc = bench.quality_check(tmp_path, 19701, "strict", ref, tmp_path)
    json.dumps(doc, allow_nan=False)
    assert doc["passed"] is (not expected)
    for name, entry in doc["scenarios"].items():
        assert entry["reasons"] == expected and entry["passed"] is (not expected)
        if expected == ["invalid_output"]:
            assert entry["failure"] == "candidate_failure"
        else:
            assert entry["determinism_psnr_db"] == entry["psnr_db"] == "inf"
        first = json.loads((tmp_path / f"raw/{name}_quality1.json").read_bytes())
        assert first["runs"][0]["mp4"]["valid_decode"] is (damage != "first")
        path = tmp_path / f"raw/{name}_quality2.json"
        assert path.exists() is (damage != "first")
        if path.exists():
            second = json.loads(path.read_bytes())["runs"][0]["mp4"]
            assert second["valid_decode"] is (damage != "second")
            assert second["audio_sha256"] == ("b" * 64 if damage == "audio" else digest)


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
    # The combined decoder must emit exactly the PCM of an audio-only decode.
    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(output), "-vn", "-map", "0:a:0",
        "-c:a", "pcm_f64le", "-f", "f64le", "pipe:1"], timeout=30)
    assert first["audio_sha256"] == hashlib.sha256(pcm).hexdigest()
    assert first["audio"]["samples"] == len(pcm) // 8
    assert first["layout"]["fps"] == "10" and first["layout"]["frames"] == 5
    assert bench.probe_mp4(output)["audio_sha256"] == first["audio_sha256"]
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    assert bench.probe_mp4(broken)["valid_decode"] is False
