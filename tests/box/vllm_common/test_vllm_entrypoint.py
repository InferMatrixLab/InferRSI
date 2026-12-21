"""CPU contract tests for the controller-side all-DP vLLM collective_rpc wrapper."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import types
import typing
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from pathlib import Path
from subprocess import TimeoutExpired
from types import SimpleNamespace

import pytest

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, source_hash
from inferrsi.box.repos.vllm_common import http_lab, vllm_entrypoint
from inferrsi.box.repos.vllm_common.config import VllmConfig
from inferrsi.box.repos.vllm_common.http_lab import NativeHttpVllmLab
from inferrsi.box.repos.vllm_common.vllm_entrypoint import (
    BOX_COLLECTIVE_RPC_PATH,
    CONTROL_TOKEN_ENV,
    attach_box_collective_rpc,
    install_build_app_hook,
    resolve_vllm_python,
)
from inferrsi.harness.executor.local_process import supervised_service

SRC = Path(__file__).resolve().parents[3] / "src"
FIXTURE_DIR = Path(__file__).resolve().parent
MODULE = "native_fixture"


class _FakeHTTPException(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class _FakeRequest:
    def __init__(self, app, body_bytes: bytes, headers: dict[str, str] | None = None) -> None:
        self.app = app
        self._body = body_bytes
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}

    async def json(self):
        return json.loads(self._body.decode("utf-8"))


class _FakeJSONResponse:
    def __init__(self, *, content, status_code: int = 200) -> None:
        self.content = content
        self.status_code = status_code


class _FakeResponse:
    def __init__(self, *, status_code: int = 200) -> None:
        self.status_code = status_code


class _FakeFastAPI:
    def __init__(self) -> None:
        self.state = SimpleNamespace()
        self.routes: list[tuple[str, object, list[str]]] = []

    def add_api_route(self, path: str, endpoint, *, methods: list[str]) -> None:
        self.routes.append((path, endpoint, list(methods)))


def _install_fastapi_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    fastapi_mod = types.ModuleType("fastapi")
    fastapi_mod.HTTPException = _FakeHTTPException
    fastapi_mod.Request = _FakeRequest
    responses_mod = types.ModuleType("fastapi.responses")
    responses_mod.JSONResponse = _FakeJSONResponse
    responses_mod.Response = _FakeResponse
    monkeypatch.setitem(sys.modules, "fastapi", fastapi_mod)
    monkeypatch.setitem(sys.modules, "fastapi.responses", responses_mod)


def _install_vllm_launcher_stubs(
    monkeypatch: pytest.MonkeyPatch, *, legacy_only: bool = False
) -> dict[str, types.ModuleType]:
    installed: dict[str, types.ModuleType] = {}

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, mod)
        installed[name] = mod
        return mod

    _pkg("vllm")
    _pkg("vllm.entrypoints")

    if not legacy_only:
        _pkg("vllm.entrypoints.launchers")
        _pkg("vllm.entrypoints.launchers.api_server")
        app_mod = types.ModuleType("vllm.entrypoints.launchers.app")

        def build_app(*_args, **_kwargs):
            return _FakeFastAPI()

        app_mod.build_app = build_app
        entry_mod = types.ModuleType("vllm.entrypoints.launchers.api_server.entry")
        entry_mod.build_app = build_app
        monkeypatch.setitem(sys.modules, "vllm.entrypoints.launchers.app", app_mod)
        monkeypatch.setitem(sys.modules, "vllm.entrypoints.launchers.api_server.entry", entry_mod)
        installed["app"] = app_mod
        installed["entry"] = entry_mod
    else:
        _pkg("vllm.entrypoints.openai")
        legacy_mod = types.ModuleType("vllm.entrypoints.openai.api_server")
        legacy_mod.build_app = lambda *_args, **_kwargs: _FakeFastAPI()
        monkeypatch.setitem(sys.modules, "vllm.entrypoints.openai.api_server", legacy_mod)
        installed["legacy"] = legacy_mod
        for absent in (
            "vllm.entrypoints.launchers",
            "vllm.entrypoints.launchers.app",
            "vllm.entrypoints.launchers.api_server",
            "vllm.entrypoints.launchers.api_server.entry",
        ):
            monkeypatch.delitem(sys.modules, absent, raising=False)

    return installed


def test_attach_box_collective_rpc_gathers_all_dp_engines_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fastapi_stubs(monkeypatch)
    app = _FakeFastAPI()

    with pytest.raises(RuntimeError, match=CONTROL_TOKEN_ENV):
        attach_box_collective_rpc(app, token="")
    with pytest.raises(RuntimeError, match="ASCII"):
        attach_box_collective_rpc(app, token="non-ascii-\u00e9")

    assert attach_box_collective_rpc(app, token="secret-token") is app
    # Second attachment is idempotent and registers no duplicate route.
    assert attach_box_collective_rpc(app, token="secret-token") is app
    assert len(app.routes) == 1
    path, handler, methods = app.routes[0]
    assert path == BOX_COLLECTIVE_RPC_PATH
    assert methods == ["POST"]
    # Concrete Request class annotation resolves via typing.get_type_hints under PEP 563.
    assert typing.get_type_hints(handler)["raw_request"] is _FakeRequest

    seen_calls: list[tuple] = []

    class _FakeDPLBCore:
        async def call_utility_all_async(self, method: str, *args):
            seen_calls.append((method, args))
            return [
                [{"dp": 0, "tp": 0}, "dp0-tp1"],
                [{"dp": 1, "tp": 0}, None],
            ]

    app.state.engine_client = SimpleNamespace(engine_core=_FakeDPLBCore())

    # Reject missing, wrong, non-ASCII, or surrogate Bearer tokens before touching engine_core.
    for bad_headers in (
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Basic secret"},
        {"Authorization": "Bearer \u00e9"},
        {"Authorization": "Bearer \ud800"},
    ):
        req = _FakeRequest(app, b'{"method":"box_boot_json"}', headers=bad_headers)
        with pytest.raises(_FakeHTTPException) as exc:
            asyncio.run(handler(req))
        assert exc.value.status_code == 401
    assert seen_calls == []

    auth = {"Authorization": "Bearer secret-token"}

    # All-DP call flattens both engines' workers and preserves None inside args (e.g. PD status).
    req = _FakeRequest(
        app,
        json.dumps(
            {
                "method": "box_pd_status",
                "args": ["status", None],
                "kwargs": {"scope": "all"},
                "timeout": 4.5,
            }
        ).encode("utf-8"),
        headers=auth,
    )
    resp = asyncio.run(handler(req))
    assert isinstance(resp, _FakeJSONResponse)
    assert resp.status_code == 200
    assert resp.content == {"results": [{"dp": 0, "tp": 0}, "dp0-tp1", {"dp": 1, "tp": 0}, None]}
    assert seen_calls == [
        ("collective_rpc", ("box_pd_status", 4.5, ("status", None), {"scope": "all"}))
    ]

    # Exact upper-bound timeout is accepted; above-bound and float-overflow integers return 400.
    max_timeout = vllm_entrypoint._MAX_TIMEOUT_SECONDS
    max_req = _FakeRequest(
        app,
        json.dumps({"method": "m", "timeout": max_timeout}).encode("utf-8"),
        headers=auth,
    )
    max_resp = asyncio.run(handler(max_req))
    assert max_resp.status_code == 200
    assert seen_calls[-1] == ("collective_rpc", ("m", float(max_timeout), (), {}))

    huge_int_timeout = f'{{"method":"m","timeout":{"1" + "0" * 400}}}'.encode("ascii")
    over_max_timeout = json.dumps({"method": "m", "timeout": max_timeout + 0.5}).encode("ascii")

    # Validation errors return HTTP 400.
    for bad_body in (
        b"{not-json",
        b"[]",
        b"{}",
        b'{"method":""}',
        b'{"method":"m","extra":1}',
        b'{"method":"m","args":[123]}',
        b'{"method":"m","kwargs":{"k":123}}',
        b'{"method":"m","timeout":true}',
        b'{"method":"m","timeout":0}',
        b'{"method":"m","timeout":-1}',
        b'{"method":"m","timeout":1e500}',
        b'{"method":"m","timeout":1e308}',
        huge_int_timeout,
        over_max_timeout,
    ):
        with pytest.raises(_FakeHTTPException) as exc:
            asyncio.run(handler(_FakeRequest(app, bad_body, headers=auth)))
        assert exc.value.status_code == 400

    # Non-list engine_core replies fail closed with HTTP 500.
    app.state.engine_client = SimpleNamespace(
        engine_core=SimpleNamespace(
            call_utility_all_async=lambda *a: asyncio.sleep(0, result="bad")
        )
    )
    with pytest.raises(_FakeHTTPException) as exc_bad_outer:
        asyncio.run(handler(_FakeRequest(app, b'{"method":"m"}', headers=auth)))
    assert exc_bad_outer.value.status_code == 500

    app.state.engine_client = SimpleNamespace(
        engine_core=SimpleNamespace(
            call_utility_all_async=lambda *a: asyncio.sleep(0, result=[["ok"], "not-a-list"])
        )
    )
    with pytest.raises(_FakeHTTPException) as exc_bad_inner:
        asyncio.run(handler(_FakeRequest(app, b'{"method":"m"}', headers=auth)))
    assert exc_bad_inner.value.status_code == 500

    # Missing engine_client fails closed with HTTP 503.
    app.state.engine_client = None
    with pytest.raises(_FakeHTTPException) as exc_503:
        asyncio.run(handler(_FakeRequest(app, b'{"method":"m"}', headers=auth)))
    assert exc_503.value.status_code == 503

    # Fallback to engine_client.collective_rpc when engine_core lacks call_utility_all_async.
    async def fallback_rpc(*, method, timeout, args, kwargs):
        assert (method, timeout, args, kwargs) == ("m", None, (), {})
        return [42]

    app.state.engine_client = SimpleNamespace(collective_rpc=fallback_rpc)
    fb_resp = asyncio.run(handler(_FakeRequest(app, b'{"method":"m"}', headers=auth)))
    assert fb_resp.content == {"results": ["42"]}

    # Malformed non-list fallback reply also fails closed with HTTP 500.
    async def bad_fallback_rpc(*_args, **_kwargs):
        return "not-a-list"

    app.state.engine_client = SimpleNamespace(collective_rpc=bad_fallback_rpc)
    with pytest.raises(_FakeHTTPException) as exc_bad_fb:
        asyncio.run(handler(_FakeRequest(app, b'{"method":"m"}', headers=auth)))
    assert exc_bad_fb.value.status_code == 500

    # Re-attaching with a different token fails closed (never silently keeps old token).
    with pytest.raises(RuntimeError, match="different control token"):
        attach_box_collective_rpc(app, token="different-token")

    # Timeout (both raised TimeoutError and real asyncio.wait_for expiry, including
    # Python 3.10's distinct asyncio.TimeoutError class) maps to HTTP 504 on both paths.
    async def slow_rpc(*_args, **_kwargs):
        raise TimeoutError("wedged")

    app.state.engine_client = SimpleNamespace(
        engine_core=SimpleNamespace(call_utility_all_async=slow_rpc)
    )
    with pytest.raises(_FakeHTTPException) as exc_504:
        asyncio.run(handler(_FakeRequest(app, b'{"method":"m","timeout":1.0}', headers=auth)))
    assert exc_504.value.status_code == 504

    monkeypatch.setattr(vllm_entrypoint, "_TIMEOUT_GRACE_SECONDS", 0.0)

    async def hanging_rpc(*_args, **_kwargs):
        await asyncio.sleep(5.0)

    app.state.engine_client = SimpleNamespace(
        engine_core=SimpleNamespace(call_utility_all_async=hanging_rpc)
    )
    with pytest.raises(_FakeHTTPException) as exc_wait_all_dp:
        asyncio.run(handler(_FakeRequest(app, b'{"method":"m","timeout":0.01}', headers=auth)))
    assert exc_wait_all_dp.value.status_code == 504

    app.state.engine_client = SimpleNamespace(collective_rpc=hanging_rpc)
    with pytest.raises(_FakeHTTPException) as exc_wait_fallback:
        asyncio.run(handler(_FakeRequest(app, b'{"method":"m","timeout":0.01}', headers=auth)))
    assert exc_wait_fallback.value.status_code == 504

    # Verify session_runtime_identity() accepts vllm_entrypoint's literal-module imports.
    from inferrsi.harness.manager._runtime import session_runtime_identity

    identity = session_runtime_identity()
    assert "box/repos/vllm_common/vllm_entrypoint.py" in identity


def test_install_build_app_hook_and_entrypoint_main(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fastapi_stubs(monkeypatch)
    mods = _install_vllm_launcher_stubs(monkeypatch, legacy_only=False)

    hooked = install_build_app_hook(token="tok-1")
    assert hooked == (
        "vllm.entrypoints.launchers.app",
        "vllm.entrypoints.launchers.api_server.entry",
    )
    app1 = mods["entry"].build_app()
    assert len(app1.routes) == 1
    assert app1.routes[0][0] == BOX_COLLECTIVE_RPC_PATH

    # Re-installing updates the token cleanly without double-wrapping build_app.
    install_build_app_hook(token="tok-2")
    app2 = mods["app"].build_app()
    assert len(app2.routes) == 1
    handler2 = app2.routes[0][1]
    app2.state.engine_client = SimpleNamespace(
        engine_core=SimpleNamespace(
            call_utility_all_async=lambda *a: asyncio.sleep(0, result=[[{"ok": True}]])
        )
    )
    with pytest.raises(_FakeHTTPException) as exc_old:
        asyncio.run(
            handler2(
                _FakeRequest(app2, b'{"method":"m"}', headers={"Authorization": "Bearer tok-1"})
            )
        )
    assert exc_old.value.status_code == 401
    ok_resp = asyncio.run(
        handler2(_FakeRequest(app2, b'{"method":"m"}', headers={"Authorization": "Bearer tok-2"}))
    )
    assert ok_resp.content == {"results": [{"ok": True}]}

    # Legacy vllm.entrypoints.openai.api_server fallback.
    legacy_mods = _install_vllm_launcher_stubs(monkeypatch, legacy_only=True)
    assert install_build_app_hook(token="tok-legacy") == ("vllm.entrypoints.openai.api_server",)
    legacy_app = legacy_mods["legacy"].build_app()
    assert len(legacy_app.routes) == 1

    # Fail closed when no vLLM launcher module is importable.
    monkeypatch.delitem(sys.modules, "vllm.entrypoints.openai.api_server", raising=False)
    monkeypatch.delitem(sys.modules, "vllm.entrypoints.openai", raising=False)
    with pytest.raises(RuntimeError, match="Unable to hook vLLM build_app"):
        install_build_app_hook(token="tok-none")

    # main() pops the control token from os.environ, disables Rust frontend, hooks build_app,
    # and delegates to vllm.entrypoints.cli.main.main().
    _install_vllm_launcher_stubs(monkeypatch, legacy_only=False)
    cli_pkg = types.ModuleType("vllm.entrypoints.cli")
    cli_pkg.__path__ = []  # type: ignore[attr-defined]
    cli_main = types.ModuleType("vllm.entrypoints.cli.main")
    observed: dict[str, object] = {}

    def fake_cli_main() -> None:
        observed["argv"] = list(sys.argv)
        observed["token_in_env"] = CONTROL_TOKEN_ENV in os.environ
        observed["rust_frontend"] = os.environ.get("VLLM_USE_RUST_FRONTEND")

    cli_main.main = fake_cli_main
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli", cli_pkg)
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", cli_main)
    monkeypatch.setenv(CONTROL_TOKEN_ENV, "tok-main")
    orig_argv = list(sys.argv)
    try:
        vllm_entrypoint.main(["serve", "demo-model", "--uds", "/tmp/v.sock"])
    finally:
        sys.argv = orig_argv
    assert observed == {
        "argv": ["vllm", "serve", "demo-model", "--uds", "/tmp/v.sock"],
        "token_in_env": False,
        "rust_frontend": "0",
    }


def test_resolve_vllm_python_and_exec_main_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Standard direct Python shebang console script.
    vllm_direct = tmp_path / "vllm-direct"
    vllm_direct.write_text(
        f"#!{sys.executable}\nfrom vllm.entrypoints.cli.main import main\nmain()\n",
        encoding="utf-8",
    )
    vllm_direct.chmod(0o755)
    assert resolve_vllm_python(str(vllm_direct)) == sys.executable

    # pip/uv space-safe #!/bin/sh '''exec' wrapper.
    vllm_sh = tmp_path / "vllm-sh"
    vllm_sh.write_text(
        f"#!/bin/sh\n'''exec' '{sys.executable}' \"$0\" \"$@\"\n' '''\n"
        "from vllm.entrypoints.cli.main import main\nmain()\n",
        encoding="utf-8",
    )
    vllm_sh.chmod(0o755)
    assert resolve_vllm_python(str(vllm_sh)) == sys.executable

    # Non-vLLM script (like CPU fake-server fixtures) is NOT wrapped.
    custom_cli = tmp_path / "fake-vllm"
    custom_cli.write_text(f"#!{sys.executable}\nprint('fixture')\n", encoding="utf-8")
    custom_cli.chmod(0o755)
    assert resolve_vllm_python(str(custom_cli)) is None

    # Verify http_lab._exec_main routes standard vllm scripts through vllm_entrypoint.
    env_file = tmp_path / "env.json"
    env_file.write_text(
        json.dumps({"env": {CONTROL_TOKEN_ENV: "tok-exec"}}),
        encoding="utf-8",
    )
    captured: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(
        http_lab.os,
        "execvpe",
        lambda file, args, env: captured.append((file, list(args), dict(env))),
    )
    http_lab._exec_main(
        ["http_lab.py", str(env_file), str(vllm_direct), "serve", "demo-model", "--uds", "/tmp/v"]
    )
    assert len(captured) == 1
    exe, argv, env = captured[0]
    assert exe == sys.executable
    assert argv == [
        sys.executable,
        "-m",
        "inferrsi.box.repos.vllm_common.vllm_entrypoint",
        "serve",
        "demo-model",
        "--uds",
        "/tmp/v",
    ]
    assert env[CONTROL_TOKEN_ENV] == "tok-exec"
    assert env["VLLM_SERVER_DEV_MODE"] == "1"


def _write_box_rpc_uds_fixture(
    path: Path,
    *,
    expose_box_rpc: bool,
    reject_box_rpc_token: bool = False,
) -> Path:
    """Create a UDS server fixture that optionally mounts token-checked /_box/collective_rpc."""
    suffix = "on" if expose_box_rpc else "off"
    if reject_box_rpc_token:
        suffix = f"{suffix}_bad_token"
    script = path / f"box_rpc_fixture_{suffix}.py"
    log_file = path / f"rpc_paths_{suffix}.json"
    script.write_text(
        f"""#!{sys.executable}
import hmac
import importlib
import json
import multiprocessing as mp
import os
import signal
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingUnixStreamServer


def _worker_loop(pipe, ext_path):
    mod_name, cls_name = ext_path.rsplit(".", 1)
    ext_cls = getattr(importlib.import_module(mod_name), cls_name)
    worker = ext_cls(False, 0)
    while True:
        method, args, kwargs = pipe.recv()
        pipe.send(getattr(worker, method)(*args, **kwargs))


if __name__ == "__main__":
    uds_path = sys.argv[sys.argv.index("--uds") + 1]
    ext_path = sys.argv[sys.argv.index("--worker-extension-cls") + 1]
    token = "mismatch" if {reject_box_rpc_token!r} else os.environ.get({CONTROL_TOKEN_ENV!r}, "")
    expose_box_rpc = {expose_box_rpc!r}
    log_path = Path({str(log_file)!r})

    ctx = mp.get_context("spawn")
    parent_pipe, child_pipe = ctx.Pipe()
    worker_proc = ctx.Process(target=_worker_loop, args=(child_pipe, ext_path), daemon=True)
    worker_proc.start()

    paused = False
    rpc_paths_seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _send(self, status, payload=None):
            raw = b"" if payload is None else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            if payload is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            if raw:
                self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {{"status": "ok"}})
            elif self.path == "/metrics":
                body = (
                    "# HELP vllm:request_success_total Total successful requests\\n"
                    'vllm:request_success_total{{engine="0",'
                    'finished_reason="stop",model_name="fake-model"}} 0\\n'
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/is_paused":
                self._send(200, {{"is_paused": paused}})
            elif self.path == "/openapi.json":
                paths = {{
                    "/health": {{"get": {{}}}},
                    "/metrics": {{"get": {{}}}},
                    "/pause": {{"post": {{"parameters": [
                        {{"name": "mode", "in": "query"}},
                        {{"name": "clear_cache", "in": "query"}},
                    ]}}}},
                    "/resume": {{"post": {{}}}},
                    "/is_paused": {{"get": {{}}}},
                    "/collective_rpc": {{"post": {{}}}},
                    "/reset_prefix_cache": {{"post": {{}}}},
                }}
                if expose_box_rpc:
                    paths[{BOX_COLLECTIVE_RPC_PATH!r}] = {{"post": {{}}}}
                self._send(200, {{"paths": paths}})
            else:
                self._send(404)

        def do_POST(self):
            global paused
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{{}}"
            if self.path.startswith("/pause"):
                paused = True
                self._send(200, {{"status": "paused"}})
            elif self.path == "/resume":
                paused = False
                self._send(200, {{"status": "resumed"}})
            elif self.path.startswith("/reset_prefix_cache"):
                self._send(200, {{"success": True}})
            elif self.path in ("/collective_rpc", {BOX_COLLECTIVE_RPC_PATH!r}):
                if self.path == {BOX_COLLECTIVE_RPC_PATH!r}:
                    if not expose_box_rpc:
                        self._send(404)
                        return
                    auth = self.headers.get("Authorization", "")
                    if not token or not hmac.compare_digest(auth, f"Bearer {{token}}"):
                        self._send(401, {{"detail": "unauthorized"}})
                        return
                rpc_paths_seen.append(self.path)
                log_path.write_text(json.dumps(rpc_paths_seen), encoding="utf-8")
                body = json.loads(raw.decode("utf-8"))
                parent_pipe.send((body["method"], body.get("args", []), body.get("kwargs", {{}})))
                res = parent_pipe.recv()
                self._send(200, {{"results": [res]}})
            else:
                self._send(404)

    def _stop(*_):
        worker_proc.terminate()
        raise SystemExit

    signal.signal(signal.SIGTERM, _stop)
    if os.path.exists(uds_path):
        os.unlink(uds_path)
    server = ThreadingUnixStreamServer(uds_path, Handler)
    os.chmod(uds_path, 0o600)
    try:
        server.serve_forever()
    finally:
        worker_proc.terminate()
        worker_proc.join(timeout=2)
""",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def test_native_http_lab_prefers_box_rpc_route_and_enforces_isolation(tmp_path: Path) -> None:
    launch_seq = 0

    @contextmanager
    def launch(argv, count):
        nonlocal launch_seq
        launch_seq += 1
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(FIXTURE_DIR), str(SRC)]),
        }
        with supervised_service(
            argv,
            tmp_path,
            env,
            tmp_path / f"dp-rpc-owned-{launch_seq}-{count}",
            {"kind": "dp-rpc-fixture"},
        ) as domain:
            proc, _ = domain
            try:
                yield domain
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=4)
                    except TimeoutExpired:
                        pass

    config = VllmConfig(
        model="fake-model",
        engine_args={
            "worker_extension_cls": f"{MODULE}.AscendExtension",
            "enable_prefix_caching": False,
        },
        allowed_modules=(MODULE,),
        allowed_targets=(f"{MODULE}:render_token",),
    )

    # 1. When /_box/collective_rpc is advertised, NativeHttpVllmLab routes RPCs through it
    #    with its per-launch Bearer token and blocks /_box/collective_rpc (HTTP 403) on loopback.
    exe_with = _write_box_rpc_uds_fixture(tmp_path, expose_box_rpc=True)
    lab = NativeHttpVllmLab(
        config, "dp-rpc-on", launch, executable=str(exe_with), require_all_dp_rpc=True
    )
    box = Box(lab, timeout=15.0)
    try:
        assert lab._collective_rpc_path == BOX_COLLECTIVE_RPC_PATH
        assert isinstance(lab._control_token, str) and len(lab._control_token) == 64

        # Verify loopback proxy blocks /_box/collective_rpc with HTTP 403 even with valid token.
        port = int(lab.base_url.rsplit(":", 1)[-1])
        with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
            conn.request(
                "POST",
                BOX_COLLECTIVE_RPC_PATH,
                b'{"method":"box_boot_json"}',
                {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {lab._control_token}",
                },
            )
            with conn.getresponse() as resp:
                resp.read()
                assert resp.status == 403

        # Source + install + uninstall work cleanly over token-authenticated /_box/collective_rpc.
        src_rec = box.source(MODULE)
        assert src_rec["code"] == "ok"
        old = src_rec["details"]["source"]
        new = old.replace("return value + 1", "return value + 9")
        patch = PatchSpec(
            "p1",
            MODULE,
            box.identity.instance_id,
            box.identity.generation,
            source_hash(old),
            ("render_token",),
            new,
        )
        assert box.install(patch)["code"] == "ok"
        assert box.uninstall()["code"] == "ok"

        seen_paths = json.loads((tmp_path / "rpc_paths_on.json").read_text(encoding="utf-8"))
        assert seen_paths and set(seen_paths) == {BOX_COLLECTIVE_RPC_PATH}
    finally:
        box.close()
        assert lab._control_token is None

    # 2. When require_all_dp_rpc=True and /_box/collective_rpc is absent, startup fails closed.
    exe_without = _write_box_rpc_uds_fixture(tmp_path, expose_box_rpc=False)
    lab_req = NativeHttpVllmLab(
        config, "dp-rpc-missing", launch, executable=str(exe_without), require_all_dp_rpc=True
    )
    with pytest.raises(BoxError, match=BOX_COLLECTIVE_RPC_PATH) as exc:
        Box(lab_req, timeout=15.0)
    assert exc.value.code == "restart_required"

    # 3. When /_box/collective_rpc rejects the token (HTTP 401), startup fails closed to in_doubt
    #    and never leaks the control token in error messages.
    exe_bad_token = _write_box_rpc_uds_fixture(
        tmp_path, expose_box_rpc=True, reject_box_rpc_token=True
    )
    lab_bad = NativeHttpVllmLab(
        config, "dp-rpc-bad-token", launch, executable=str(exe_bad_token), require_all_dp_rpc=True
    )
    with pytest.raises(BoxError, match="HTTP 401") as bad_exc:
        Box(lab_bad, timeout=15.0)
    assert bad_exc.value.code == "in_doubt"
    assert lab_bad._control_token is None
    assert "Bearer" not in str(bad_exc.value)
    assert stat.S_IMODE(tmp_path.stat().st_mode) >= 0
