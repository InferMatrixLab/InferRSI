"""Contract tests for the native vLLM HTTP and EngineCore adapters."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from http.client import HTTPConnection
from pathlib import Path
from subprocess import TimeoutExpired
from time import monotonic, sleep

import pytest

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.repos.vllm_ascend import VllmAscendConfig
from inferrsi.box.repos.vllm_common import NativeVllmServeLab, VllmConfig
from inferrsi.harness.executor.local_process import supervised_service

MODULE = "native_fixture"
TARGET = f"{MODULE}:render_token"
SRC = Path(__file__).resolve().parents[3] / "src"

pytestmark = pytest.mark.skipif(os.name != "posix", reason="native Box uses Unix sockets and flock")


def _launch(tmp_path, backend, drain="quiesce", ranks=1, *, graphs=False, use_jit=False):
    engine = tmp_path / "vllm" / "v1" / "engine"
    engine.mkdir(parents=True)
    for package in (engine, engine.parent, engine.parent.parent):
        (package / "__init__.py").touch()
    (engine / "core.py").write_text("from native_fixture import EngineCoreProc\n", encoding="utf-8")
    (tmp_path / "sitecustomize.py").write_text(
        "import os\nos.environ['DOWNSTREAM_SITECUSTOMIZE'] = 'loaded'\n", encoding="utf-8"
    )
    executable = tmp_path / "vllm-cli"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import sys\nfrom native_fixture import serve\n"
        "if __name__ == '__main__':\n    serve(sys.argv[1:])\n",
        encoding="utf-8",
    )
    executable.chmod(0o700)
    cfg = VllmAscendConfig if backend == "Ascend" else VllmConfig
    config = cfg(
        model="fixture",
        engine_args={
            "worker_extension_cls": f"native_fixture.{backend}Extension",
            "enable_prefix_caching": drain == "quiesce" and not graphs,
            "enforce_eager": not graphs,
            "tensor_parallel_size": ranks,
            "enable_expert_parallel": ranks > 1,
        },
        allowed_modules=(MODULE,),
        allowed_targets=(
            TARGET,
            f"{MODULE}:core_value",
            *((f"{MODULE}:render_kernel",) if use_jit else ()),
        ),
        env={"BOX_FIXTURE_USE_JIT": "1"} if use_jit else {},
    )

    @contextmanager
    def launch(argv, count):
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(map(str, (tmp_path, SRC, Path(__file__).parent))),
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
        }
        with supervised_service(
            argv,
            tmp_path,
            env,
            tmp_path / f"owned-{count}",
            {"kind": "native-box-fixture"},
        ) as domain:
            process, _ = domain
            try:
                yield domain
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=4)
                    except TimeoutExpired:
                        pass

    lab = NativeVllmServeLab(config, "cpu-fixture", launch, executable=str(executable), drain=drain)
    try:
        box = Box(lab, timeout=7.0)
    except Exception as exc:
        log = tmp_path / "owned-1" / "stderr.log"
        message = log.read_text(encoding="utf-8") if log.is_file() else "missing startup log"
        raise AssertionError(message) from exc
    return lab, box


def _request(lab, path, payload=None, headers=None):
    connection = HTTPConnection("127.0.0.1", int(lab.base_url.rsplit(":", 1)[-1]), timeout=8)
    try:
        if payload is None:
            connection.request("GET", path, headers=headers or {})
        else:
            connection.request("POST", path, json.dumps(payload), headers or {})
        return connection, connection.getresponse()
    except BaseException:
        connection.close()
        raise


def _status(lab, path, payload=None, headers=None):
    connection, response = _request(lab, path, payload, headers)
    with closing(connection), response:
        return response.status


def _wait(check):
    deadline = monotonic() + 5
    while not check():
        assert monotonic() < deadline
        sleep(0.01)


def _assert_ok(receipt):
    assert receipt["code"] == "ok", receipt
    return receipt["details"]


def _patch(box, patch_id):
    observed = _assert_ok(box.source(MODULE))
    old = observed["source"]
    new = old.replace("return value + 1", "return value + 6")
    assert old != new
    return PatchSpec(
        patch_id=patch_id,
        module=MODULE,
        source=new,
        targets=("render_token",),
        base_hash=observed["source_hash"],
        instance_id=box.identity.instance_id,
        generation=box.identity.generation,
        baseline_revision="fixture-base",
        candidate_revision="fixture-candidate",
    )


def _visible(lab, tokens):
    connection, response = _request(lab, "/v1/completions", {"prompt": "public", "max_tokens": 2})
    with closing(connection), response:
        assert response.status == 200
        assert json.load(response)["choices"][0]["token_ids"] == tokens


@pytest.mark.parametrize("backend", ["Ascend", "Cuda"])
def test_native_http_witness_and_strict_sse_drain(tmp_path, backend):
    lab, box = _launch(tmp_path, backend)
    try:
        assert _status(lab, "/health") == 200
        assert _status(lab, "/metrics") == 200
        assert _status(lab, "/collective_rpc", {}) == 404
        assert _status(lab, "/v1/load_lora_adapter", {}) == 404
        assert _status(lab, "/inference/v1/abort_requests", {}) == 404
        assert (
            _status(
                lab,
                "/tokenize",
                {"prompt": "abc"},
                {
                    "x-inferrsi-box-window": "a" * 32,
                },
            )
            == 503
        )
        assert lab.startup["pid"] != lab.startup["worker"]["pid"]
        assert lab.startup["worker"]["device_prefix"] == ("npu" if backend == "Ascend" else "cuda")
        patch = _patch(box, "editable")

        def while_streaming(prompt, method, first_token):
            request = {"prompt": prompt, "stream": True, "max_tokens": 2}
            connection, response = _request(lab, "/v1/completions", request)
            with closing(connection), response, ThreadPoolExecutor() as pool:
                _wait(lambda: (tmp_path / f"{prompt}.waiting").is_file())
                first = json.loads(response.readline()[5:])
                assert first["choices"][0]["token_ids"] == [first_token]
                mutation = pool.submit(method)
                try:
                    _wait(lambda: _status(lab, "/tokenize", {"prompt": "plain"}) == 503)
                    assert _status(lab, "/health") == 200
                    assert not mutation.done()
                finally:
                    (tmp_path / f"{prompt}.release").touch()
                assert response.read().endswith(b"data: [DONE]\n\n")
                _assert_ok(mutation.result())

        while_streaming("hold-install", lambda: box.install(patch), 1)
        _visible(lab, [6, 7])
        streamed = _assert_ok(
            box.check(
                "generate",
                {
                    "prompt": "check",
                    "stream": True,
                    "sampling_params": {"max_tokens": 2},
                },
            )
        )
        assert streamed["output"]["token_ids"] == [6, 7]
        assert streamed["witnesses"][TARGET]["calls"] == 2
        concurrent = _assert_ok(
            box.check(
                "generate",
                {
                    "prompts": ["check1", "check2"],
                    "concurrent": True,
                    "sampling_params": {"max_tokens": 2},
                },
            )
        )
        assert len(concurrent["output"]["outputs"]) == 2
        assert concurrent["witnesses"][TARGET]["calls"] == 4
        tokenized = _assert_ok(box.check("tokenize", {"prompt": "abc"}))
        assert tokenized["output"]["token_ids"] == [97, 98, 99]
        assert tokenized["witnesses"][TARGET]["calls"] == 0
        while_streaming("hold-reset", box.reset, 6)
        while_streaming("hold-uninstall", box.uninstall, 6)
        _visible(lab, [1, 2])
        stale = replace(_patch(box, "bad-base"), base_hash="0" * 64)
        assert box.install(stale)["code"] == "base_mismatch"
        _visible(lab, [1, 2])
    finally:
        assert box.close() is True
        assert lab.cleanup_proof["domain_empty"] is True


def test_private_check_excludes_public_inference(tmp_path):
    lab, box = _launch(tmp_path, "Cuda")
    try:
        _assert_ok(box.source(MODULE))
        with ThreadPoolExecutor() as pool:
            check = pool.submit(box.check, "generate", {"prompt": "hold-check", "stream": True})
            try:
                _wait(lambda: (tmp_path / "hold-check.waiting").is_file())
                assert _status(lab, "/v1/completions", {"prompt": "cannot mix"}) == 503
                assert _status(lab, "/tokenize", {"prompt": "cannot mix"}) == 503
            finally:
                (tmp_path / "hold-check.release").touch()
            assert _assert_ok(check.result())["witnesses"][TARGET]["calls"] == 16
        _visible(lab, [1, 2])
    finally:
        assert box.close() is True


def test_step_gap_and_commit_failure_quarantine(tmp_path):
    lab, box = _launch(tmp_path, "Cuda", drain="step_gap")
    try:
        patch = _patch(box, "editable")
        connection, response = _request(
            lab,
            "/v1/completions",
            {
                "prompt": "hold-gap",
                "stream": True,
                "max_tokens": 2,
            },
        )
        with closing(connection), response:
            try:
                _wait(lambda: (tmp_path / "hold-gap.waiting").is_file())
                _assert_ok(box.install(patch))
                _visible(lab, [6, 7])
            finally:
                (tmp_path / "hold-gap.release").touch()
            assert response.read().endswith(b"data: [DONE]\n\n")
        _assert_ok(box.uninstall())
        assert box.install(_patch(box, "commit-timeout"))["code"] == "in_doubt"
        assert box.isolated
        assert _status(lab, "/tokenize", {"prompt": "closed"}) == 503
        assert box.source(MODULE)["code"] == "in_doubt"
        assert _assert_ok(box.reset("respawn"))["old_domain_empty"] is True
        _visible(lab, [1, 2])
    finally:
        assert box.close() is True
        assert lab.cleanup_proof["domain_empty"] is True


def test_deadline_after_valid_commit_closes_http(tmp_path, monkeypatch):
    lab, box = _launch(tmp_path, "Cuda")
    try:
        patch = _patch(box, "late-result")
        exchange = lab.exchange

        def delayed_receipt(data, deadline, cancellation):
            result = exchange(data, deadline, cancellation)
            sleep(max(0, deadline - monotonic()) + 0.01)
            return result

        monkeypatch.setattr(lab, "exchange", delayed_receipt)
        monkeypatch.setattr(box, "_timeout", 0.5)
        assert box.install(patch)["code"] == "in_doubt"
        assert box.isolated
        assert _status(lab, "/tokenize", {"prompt": "closed"}) == 503
        assert _status(lab, "/health") == 200
    finally:
        assert box.close() is True
        assert lab.cleanup_proof["domain_empty"] is True
