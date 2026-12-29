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
    assert [native.plan(False).count(m) for m in native.MODES] == [5, 10, 10]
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


def test_trace_checks_and_crash_classification(tmp_path):
    log = tmp_path / "server.log"
    result = dict(mode="sync", completed=2, phase="verify")
    for rank in range(4):
        folder = tmp_path / f"host_{rank}_100_ascend_pt"
        folder.mkdir()
        (folder / "data").write_bytes(b"trace")
    log.write_text("")
    native.evidence(log, tmp_path, result)
    assert not result["ok"] and len(result["missing_sync"]) == 8
    log.write_text("\n".join(result["missing_sync"]))
    native.evidence(log, tmp_path, result)
    assert result["ok"]
    (folder / "data").write_bytes(b"")
    native.evidence(log, tmp_path, result)
    assert not result["ok"] and result["raw_workers"] == 3
    log.write_text("Segfault encountered\naclshmemi_call_barrier_on_stream_kernel")
    native.evidence(log, tmp_path, result)
    assert not result["ok"] and result["shmem_crash"]


def test_native_isolation_and_continuation(tmp_path, monkeypatch):
    checkout = tmp_path / "upstream"
    worker = Path("vllm_omni/diffusion/worker/diffusion_worker.py")
    (checkout / worker).parent.mkdir(parents=True)
    (checkout / worker).write_text("original")
    monkeypatch.setattr(native, "SOURCE", checkout)
    monkeypatch.setattr(native, "ARTIFACTS", tmp_path)
    server = {"serve_args": {}, "stage_overrides": {}}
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
        assert ("synchronize" in (cwd / worker).read_text()) == (len(seen) == 3)
        assert (checkout / worker).read_text() == "original"

    def evidence(log, traces, row):
        row.update(ok=row["mode"] != "native", shmem_crash=row["mode"] == "native")

    monkeypatch.setattr(native.subprocess, "Popen", launch)
    monkeypatch.setattr(native, "evidence", evidence)
    assert native.main() == 1
    assert seen[:2] == [checkout, checkout] and seen[2] != checkout
    assert not seen[2].exists()
    totals = json.loads((tmp_path / "hunyuan-native-summary.json").read_bytes())["totals"]
    assert totals["native"]["failure_rate"] == 1
    assert totals["sync"]["failure_rate"] == 0
    assert os.environ["PYTHONPATH"] == "must-not-propagate"
