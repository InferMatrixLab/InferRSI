"""CPU checks for the temporary standalone Hunyuan reproduction."""

import base64
import json
import os
import runpy
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from hunyuan import native_profile as native


@pytest.mark.parametrize("flag", ["smoke", "1"])
def test_native_pipeline_is_opt_in(flag):
    uploader = Path(__file__).resolve().parents[2] / ".buildkite/upload_pipeline.py"
    pipeline = runpy.run_path(str(uploader))["pipeline_for"]
    normal = pipeline({"NIGHTLY": "1"})
    assert "hunyuan-native-profile" not in str(normal)
    assert pipeline({"NIGHTLY": "1", "HUNYUAN_NATIVE_PROFILE": "0"}) == normal
    build, job = pipeline({"NIGHTLY": "1", "HUNYUAN_NATIVE_PROFILE": flag})["steps"]
    assert build == normal["steps"][0]["steps"][0]
    assert job["agents"]["queue"] == "910B2_4"
    assert job["depends_on"] == build["key"]
    assert set(job["secrets"]) == {"SWR_USERNAME", "SWR_PASSWORD"}
    assert job["command"].endswith("--smoke") == (flag == "smoke")
    assert [native.plan(False).count(m) for m in native.MODES] == [6, 6, 6, 6]
    assert native.plan(True) == ("off", "native", "collective", "level0")
    with pytest.raises(ValueError, match="HUNYUAN_NATIVE_PROFILE"):
        pipeline({"HUNYUAN_NATIVE_PROFILE": "true"})


@pytest.mark.parametrize("mode", native.MODES)
def test_native_http_order(mode):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            calls.append((self.path, json.loads(self.rfile.read(length))))
            self.do_GET()
            self.wfile.write(json.dumps({
                "data": [{"b64_json": base64.b64encode(b"image").decode()}], "status": "SUCCESS",
            }).encode())

    with HTTPServer((native.HOST, 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = {"completed": 0}
            native.exercise(SimpleNamespace(poll=lambda: None), server.server_port, mode,
                            {"seed": 42}, result)
        finally:
            server.shutdown()
            thread.join()
    image = ("/v1/images/generations", {"seed": 42})
    start = ("/start_profile", {"profiler_kwargs": {"on_trace_ready": None}})
    assert calls == ([image] * 3 if mode == "off" else [
        image, start, image, image, ("/stop_profile", {}),
    ])
    assert result == {"completed": 2, "phase": "verify"}


@pytest.mark.parametrize("mode", ["collective", "level0"])
def test_trace_checks_and_crash_classification(tmp_path, mode):
    log = tmp_path / "server.log"
    result = dict(mode=mode, completed=2, phase="verify")
    for rank in range(4):
        folder = tmp_path / f"host_{rank}_100_ascend_pt"
        folder.mkdir()
        (folder / "data").write_bytes(b"trace")
    log.write_text("")
    native.evidence(log, tmp_path, result)
    assert not result["ok"] and len(result["missing_markers"]) == 4
    log.write_text("\n".join(result["missing_markers"]))
    native.evidence(log, tmp_path, result)
    assert result["ok"]
    with log.open("a") as stream:
        stream.write("\nNPU symmetric memory Ulysses initialized")
    native.evidence(log, tmp_path, result)
    assert result["ok"] == (mode == "level0")
    (folder / "data").write_bytes(b"")
    native.evidence(log, tmp_path, result)
    assert not result["ok"] and result["raw_workers"] == 3
    log.write_text("Segfault encountered\naclshmemi_call_barrier_on_stream_kernel")
    native.evidence(log, tmp_path, result)
    assert not result["ok"] and result["shmem_crash"]


def test_native_isolation_and_continuation(tmp_path, monkeypatch):
    checkout = tmp_path / "upstream"
    for name, code in [
        (native.ULYSSES, "        self._ulysses_a2a_permute = ulysses_a2a_permute"),
        (native.PROFILER, """        kwargs = dict(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        )
        return torch_npu.profiler.profile(**kwargs)"""),
    ]:
        (checkout / name).parent.mkdir(parents=True)
        (checkout / name).write_text("class Worker:\n    def init(self):\n" + code)
    monkeypatch.setattr(native, "SOURCE", checkout)
    monkeypatch.setattr(native, "ARTIFACTS", tmp_path)
    parallel = {"ulysses_a2a_backend": "copy_engine"}
    server = {"serve_args": {}, "stage_overrides": {"0": {"parallel_config": parallel}}}
    monkeypatch.setattr(native, "configuration", lambda path: (server, {}))
    monkeypatch.setattr(sys, "argv", ["native_profile.py", "--smoke"])
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        snapshot_download=lambda name, local_files_only: tmp_path,
    ))
    monkeypatch.setattr(native.subprocess, "check_output",
                        lambda cmd, **kw: "rev" if "rev-parse" in cmd else b"")
    monkeypatch.setenv("PYTHONPATH", "must-not-propagate")
    monkeypatch.setattr(native, "terminate", lambda proc: None)
    monkeypatch.setattr(native, "exercise", lambda *args: None)
    seen = []

    def launch(command, *, cwd, env, **kwargs):
        seen.append(cwd)
        assert env["PYTHONPATH"] == str(cwd)
        assert command[1:4] == ["-m", "vllm_omni.entrypoints.cli.main", "serve"]
        assert ("--profiler-config" in command) == (len(seen) > 1)
        mode = native.MODES[len(seen) - 1]
        config = json.loads(command[-1])["0"]["parallel_config"]
        assert config["ulysses_a2a_backend"] == ("nccl" if mode == "collective" else "copy_engine")
        assert ("native-collective" in (cwd / native.ULYSSES).read_text()) == (mode == "collective")
        profiler = (cwd / native.PROFILER).read_text()
        assert ("Level0" in profiler) == (mode == "level0")
        assert ("AiCoreNone" in profiler) == (mode == "level0")

    def evidence(log, traces, row):
        row.update(ok=row["mode"] != "native", shmem_crash=row["mode"] == "native")

    monkeypatch.setattr(native.subprocess, "Popen", launch)
    monkeypatch.setattr(native, "evidence", evidence)
    assert native.main() == 1
    assert seen[:2] == [checkout, checkout] and seen[2] != checkout
    assert len(seen) == 4 and not any(path.exists() for path in seen[2:])
    assert seen[2] != seen[3]
    totals = json.loads((tmp_path / "hunyuan-native-summary.json").read_bytes())["totals"]
    assert totals["native"]["failure_rate"] == 1
    assert totals["collective"]["failure_rate"] == totals["level0"]["failure_rate"] == 0
    assert os.environ["PYTHONPATH"] == "must-not-propagate"


def test_abort_on_upstream_drift(tmp_path):
    (tmp_path / native.ULYSSES).parent.mkdir(parents=True)
    (tmp_path / native.ULYSSES).write_text("changed")
    with pytest.raises(ValueError, match="upstream collective"):
        native.prepare(tmp_path, tmp_path / "copy", "collective")
