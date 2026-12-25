"""vLLM API server launcher wrapper adding an all-DP Box collective_rpc route.

Upstream vLLM's ``DPLBAsyncMPClient.call_utility_async()`` executes utility RPCs
across every data-parallel engine via ``call_utility_all_async()`` and then
returns only ``[0]``, silently discarding worker replies from DP ranks
``1..DP-1`` when ``AsyncMPClient.collective_rpc_async()`` delegates to it.

Following the same controller-side launcher-wrapper pattern as RedRSI-Serve's
``vllm_entrypoint``, this module wraps vLLM's native ``build_app`` in-process
without patching upstream vLLM, attaching one token-authenticated controller
route (``POST /_box/collective_rpc``) on the owner-only UDS FastAPI app that
calls ``engine_core.call_utility_all_async("collective_rpc", ...)`` and flattens
worker results across all DP engines in engine order.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
import os
import re
import shlex
import shutil
import sys
from collections.abc import Callable
from http import HTTPStatus
from pathlib import Path
from typing import Any

BOX_COLLECTIVE_RPC_PATH = "/_box/collective_rpc"
CONTROL_TOKEN_ENV = "INFERRSI_BOX_CONTROL_TOKEN"
_ALLOWED_BODY_KEYS = frozenset({"method", "args", "kwargs", "timeout"})
_ATTACHED_ATTR = "_inferrsi_box_collective_rpc_attached"
_ORIGINAL_BUILD_APP_ATTR = "_inferrsi_box_original_build_app"
_TIMEOUT_GRACE_SECONDS = 5.0
_MAX_TIMEOUT_SECONDS = 86_400.0
_MAX_SCRIPT_INSPECT_BYTES = 4096
_PYTHON_BASENAME_RE = re.compile(r"python(?:3(?:\.\d+)?)?")


def _resolve_token(token: str | None) -> str:
    resolved = os.environ.get(CONTROL_TOKEN_ENV, "") if token is None else token
    if not isinstance(resolved, str) or not resolved:
        raise RuntimeError(
            f"Box all-DP collective_rpc requires a non-empty {CONTROL_TOKEN_ENV} token"
        )
    try:
        resolved.encode("ascii")
    except UnicodeEncodeError as exc:
        raise RuntimeError(
            f"Box all-DP collective_rpc {CONTROL_TOKEN_ENV} token must be ASCII"
        ) from exc
    return resolved


def _parse_rpc_payload(
    body: Any,
) -> tuple[str, tuple[str | None, ...], dict[str, str | None], float | None]:
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")
    unknown = set(body) - _ALLOWED_BODY_KEYS
    if unknown:
        raise ValueError(f"Unexpected request fields: {sorted(unknown)}")
    method = body.get("method")
    if not isinstance(method, str) or not method:
        raise ValueError("Request body must include a non-empty string 'method'")

    raw_args = body.get("args", [])
    if not isinstance(raw_args, list) or any(
        item is not None and not isinstance(item, str) for item in raw_args
    ):
        raise ValueError("'args' must be a list of strings or null")

    raw_kwargs = body.get("kwargs", {})
    if not isinstance(raw_kwargs, dict) or any(
        not isinstance(k, str) or (v is not None and not isinstance(v, str))
        for k, v in raw_kwargs.items()
    ):
        raise ValueError("'kwargs' must be an object mapping strings to strings or null")

    timeout = body.get("timeout")
    timeout_val: float | None = None
    if timeout is not None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("'timeout' must be a positive finite number or null")
        try:
            timeout_val = float(timeout)
        except OverflowError as exc:
            raise ValueError("'timeout' exceeds finite float range") from exc
        if (
            not math.isfinite(timeout_val)
            or timeout_val <= 0
            or timeout_val > _MAX_TIMEOUT_SECONDS
        ):
            raise ValueError(
                f"'timeout' must be a positive finite number <= {_MAX_TIMEOUT_SECONDS:g} or null"
            )

    return (
        method,
        tuple(raw_args),
        dict(raw_kwargs),
        timeout_val,
    )


def _serialize_results(results: list[Any]) -> list[Any]:
    response: list[Any] = []
    for result in results:
        if result is None or isinstance(result, (dict, list)):
            response.append(result)
        else:
            response.append(str(result))
    return response


async def _dispatch_all_dp_collective_rpc(
    engine_client: Any,
    *,
    method: str,
    timeout: float | None,
    args: tuple[str | None, ...],
    kwargs: dict[str, str | None],
) -> list[Any] | None:
    core = getattr(engine_client, "engine_core", None)
    call_all = getattr(core, "call_utility_all_async", None)
    if callable(call_all):
        coro = call_all("collective_rpc", method, timeout, args, kwargs)
        per_engine = (
            await asyncio.wait_for(coro, timeout=timeout + _TIMEOUT_GRACE_SECONDS)
            if timeout is not None
            else await coro
        )
        if not isinstance(per_engine, list):
            raise RuntimeError("engine_core.call_utility_all_async did not return a list")
        flattened: list[Any] = []
        for workers in per_engine:
            if not isinstance(workers, list):
                raise RuntimeError(
                    "engine_core.call_utility_all_async returned a non-list engine reply"
                )
            flattened.extend(workers)
        return flattened

    collective_rpc = getattr(engine_client, "collective_rpc", None)
    if not callable(collective_rpc):
        raise RuntimeError("engine_client does not expose collective_rpc")
    coro = collective_rpc(method=method, timeout=timeout, args=args, kwargs=kwargs)
    results = (
        await asyncio.wait_for(coro, timeout=timeout + _TIMEOUT_GRACE_SECONDS)
        if timeout is not None
        else await coro
    )
    if results is not None and not isinstance(results, list):
        raise RuntimeError("engine_client.collective_rpc did not return a list")
    return results


def attach_box_collective_rpc(app: Any, *, token: str | None = None) -> Any:
    """Attach the token-authenticated ``POST /_box/collective_rpc`` route to a FastAPI app."""
    expected_token = _resolve_token(token)
    token_digest = hashlib.sha256(expected_token.encode("utf-8")).hexdigest()
    state = getattr(app, "state", None)
    if state is not None:
        existing_digest = getattr(state, _ATTACHED_ATTR, None)
        if isinstance(existing_digest, str):
            if hmac.compare_digest(existing_digest, token_digest):
                return app
            raise RuntimeError(
                "Box collective_rpc is already attached with a different control token"
            )

    from fastapi import HTTPException, Request
    from fastapi.responses import JSONResponse, Response

    expected_header_bytes = f"Bearer {expected_token}".encode("ascii")

    async def box_collective_rpc(raw_request):
        auth_header = raw_request.headers.get("authorization", "")
        if not isinstance(auth_header, str):
            raise HTTPException(
                status_code=HTTPStatus.UNAUTHORIZED.value,
                detail="Invalid Box control token",
            )
        try:
            auth_bytes = auth_header.encode("ascii")
        except UnicodeEncodeError as exc:
            raise HTTPException(
                status_code=HTTPStatus.UNAUTHORIZED.value,
                detail="Invalid Box control token",
            ) from exc
        if not hmac.compare_digest(auth_bytes, expected_header_bytes):
            raise HTTPException(
                status_code=HTTPStatus.UNAUTHORIZED.value,
                detail="Invalid Box control token",
            )
        try:
            body = await raw_request.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"JSON decode error: {exc}",
            ) from exc
        try:
            method, args, kwargs, timeout = _parse_rpc_payload(body)
        except ValueError as exc:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=str(exc),
            ) from exc

        engine_client = getattr(raw_request.app.state, "engine_client", None)
        if engine_client is None:
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                detail="vLLM engine_client is not initialized",
            )

        try:
            results = await _dispatch_all_dp_collective_rpc(
                engine_client,
                method=method,
                timeout=timeout,
                args=args,
                kwargs=kwargs,
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise HTTPException(
                status_code=HTTPStatus.GATEWAY_TIMEOUT.value,
                detail=f"Box collective_rpc ({method}) timed out",
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
                detail=str(exc),
            ) from exc

        if results is None:
            return Response(status_code=HTTPStatus.OK.value)
        return JSONResponse(content={"results": _serialize_results(results)})

    # Bind the concrete Request class (not a PEP 563 string) so FastAPI's
    # typing.get_type_hints() resolves raw_request without globals lookup.
    box_collective_rpc.__annotations__ = {"raw_request": Request}
    app.add_api_route(BOX_COLLECTIVE_RPC_PATH, box_collective_rpc, methods=["POST"])
    if state is not None:
        setattr(state, _ATTACHED_ATTR, token_digest)
    return app


def _wrap_module_build_app(module: Any, expected_token: str) -> bool:
    current: Callable[..., Any] | None = getattr(module, "build_app", None)
    if not callable(current):
        return False
    original = getattr(current, _ORIGINAL_BUILD_APP_ATTR, current)

    def build_app_with_box_rpc(*args: Any, **kwargs: Any) -> Any:
        app = original(*args, **kwargs)
        return attach_box_collective_rpc(app, token=expected_token)

    setattr(build_app_with_box_rpc, _ORIGINAL_BUILD_APP_ATTR, original)
    module.build_app = build_app_with_box_rpc
    return True


def _try_import_launcher(loader: Callable[[], Any], module_name: str) -> Any | None:
    try:
        return loader()
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing and (module_name == missing or module_name.startswith(f"{missing}.")):
            return None
        raise


def _load_launchers_app() -> Any:
    import vllm.entrypoints.launchers.app as module

    return module


def _load_launchers_api_server_entry() -> Any:
    import vllm.entrypoints.launchers.api_server.entry as module

    return module


def _load_legacy_api_server() -> Any:
    import vllm.entrypoints.openai.api_server as module

    return module


def install_build_app_hook(*, token: str | None = None) -> tuple[str, ...]:
    """Wrap vLLM's ``build_app`` entrypoint(s) to register ``POST /_box/collective_rpc``."""
    expected_token = _resolve_token(token)
    hooked: list[str] = []
    primary_loaders: tuple[tuple[str, Callable[[], Any]], ...] = (
        ("vllm.entrypoints.launchers.app", _load_launchers_app),
        ("vllm.entrypoints.launchers.api_server.entry", _load_launchers_api_server_entry),
    )
    for mod_name, loader in primary_loaders:
        module = _try_import_launcher(loader, mod_name)
        if module is not None and _wrap_module_build_app(module, expected_token):
            hooked.append(mod_name)

    if not hooked:
        legacy_name = "vllm.entrypoints.openai.api_server"
        legacy = _try_import_launcher(_load_legacy_api_server, legacy_name)
        if legacy is not None and _wrap_module_build_app(legacy, expected_token):
            hooked.append(legacy_name)

    if not hooked:
        raise RuntimeError(
            "Unable to hook vLLM build_app to attach /_box/collective_rpc "
            "(no supported vLLM API server launcher module found)"
        )
    return tuple(hooked)


def _is_python_basename(path_or_name: str) -> bool:
    base = Path(path_or_name).name.lower()
    return _PYTHON_BASENAME_RE.fullmatch(base) is not None


def _parse_python_shebang(lines: list[str], path_env: str | None) -> str | None:
    shebang_line = lines[0]
    if not shebang_line.startswith("#!"):
        return None
    try:
        tokens = shlex.split(shebang_line[2:].strip())
    except ValueError:
        return None
    if not tokens:
        return None
    first = tokens[0]
    if _is_python_basename(first):
        candidate = first
    elif Path(first).name == "env":
        rest = [tok for tok in tokens[1:] if tok != "-S" and "=" not in tok]
        if not rest or not _is_python_basename(rest[0]):
            return None
        candidate = shutil.which(rest[0], path=path_env) or ""
    elif Path(first).name == "sh" and len(lines) >= 2 and lines[1].startswith("'''exec' "):
        try:
            exec_tokens = shlex.split(lines[1][len("'''exec' ") :].strip())
        except ValueError:
            return None
        if not exec_tokens or not _is_python_basename(exec_tokens[0]):
            return None
        candidate = exec_tokens[0]
    else:
        return None
    if not candidate:
        return None
    resolved = (
        shutil.which(candidate, path=path_env)
        if not Path(candidate).is_absolute()
        else candidate
    )
    if not resolved or not os.access(resolved, os.X_OK):
        return None
    return resolved


def resolve_vllm_python(executable: str, path_env: str | None = None) -> str | None:
    """Return the target Python interpreter if ``executable`` is a standard vLLM CLI script."""
    if not executable:
        return None
    exe_path = shutil.which(executable, path=path_env)
    if not exe_path:
        return None
    try:
        raw = Path(exe_path).read_bytes()[:_MAX_SCRIPT_INSPECT_BYTES]
    except OSError:
        return None
    if not raw.startswith(b"#!"):
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    lines = text.splitlines()
    if not lines:
        return None
    if "vllm.entrypoints.cli.main" not in text:
        return None
    return _parse_python_shebang(lines, path_env)


def main(argv: list[str] | None = None) -> None:
    """Run vLLM's native CLI in-process after hooking ``build_app`` for all-DP collective_rpc."""
    token = _resolve_token(None)
    # Remove the token from process env before vLLM spawns EngineCore/Worker children.
    os.environ.pop(CONTROL_TOKEN_ENV, None)
    os.environ["VLLM_USE_RUST_FRONTEND"] = "0"
    install_build_app_hook(token=token)
    from vllm.entrypoints.cli.main import main as vllm_cli_main

    cli_args = list(sys.argv[1:] if argv is None else argv)
    previous_argv = sys.argv
    sys.argv = ["vllm", *cli_args]
    try:
        vllm_cli_main()
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    main()
