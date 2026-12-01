"""Box Lab for an owned native vLLM HTTP service."""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

from ...protocol import (
    MAX_MESSAGE_BYTES,
    SCHEMA_VERSION,
    BoxError,
    Command,
    Identity,
    decode,
    encode,
)
from .admission import WINDOW_HEADER, Admission
from .config import parse_workload
from .core_hook import remaining
from .host import read_frame
from .owned import OwnedLab

_MIDDLEWARE = "inferrsi.box.repos.vllm_common.admission.BoxAdmissionMiddleware"
_MANAGED_OPTIONS = {
    "--config",
    "--host",
    "--port",
    "--uds",
    "--headless",
    "--api-server-count",
    "--middleware",
    "--distributed-executor-backend",
    "--worker-extension-cls",
    "--enable-prefix-caching",
    "--disable-prefix-caching",
    "--no-enable-prefix-caching",
}


class NativeVllmServeLab(OwnedLab):
    """Manage one native ``vllm serve`` process domain using the Box Lab protocol."""

    def __init__(
        self,
        config,
        lease_id,
        launch,
        *,
        port=None,
        executable="vllm",
        serve_args=(),
        drain="quiesce",
    ):
        super().__init__(config, lease_id, launch)
        if drain not in {"quiesce", "step_gap"}:
            raise ValueError("drain must be quiesce or step_gap")
        if drain == "step_gap" and (
            config.prefix_caching_enabled or not config.effective_engine_args()["enforce_eager"]
        ):
            raise ValueError("step_gap requires eager execution with prefix caching disabled")
        if any(arg.split("=", 1)[0].replace("_", "-") in _MANAGED_OPTIONS for arg in serve_args):
            raise ValueError("serve_args overrides a Box-managed native serving option")
        self.drain = drain
        self.port = port
        self.executable = executable
        self.serve_args = tuple(serve_args)
        self.base_url = None

    def _argv(self, launch_config, port):
        engine_args = self.config.effective_engine_args()
        extension = engine_args.pop("worker_extension_cls")
        engine_args.pop("model")
        engine_args.pop("distributed_executor_backend")
        engine_args.pop("enable_prefix_caching")
        cache = (
            "--enable-prefix-caching"
            if self.config.prefix_caching_enabled
            else ("--disable-prefix-caching")
        )
        argv = [
            sys.executable,
            "-m",
            "inferrsi.box.repos.vllm_common.bootstrap",
            str(launch_config),
            self.executable,
            "serve",
            self.config.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-server-count",
            "1",
            "--distributed-executor-backend",
            "mp",
            "--worker-extension-cls",
            extension,
            "--middleware",
            _MIDDLEWARE,
            cache,
        ]
        for key, value in engine_args.items():
            flag = "--" + key.replace("_", "-")
            if flag in _MANAGED_OPTIONS:
                raise ValueError(f"engine_args overrides Box-managed option {flag}")
            if value is True:
                argv.append(flag)
            elif value is not False and value is not None:
                argv.append(flag)
                if isinstance(value, dict):
                    argv.append(json.dumps(value))
                elif isinstance(value, (list, tuple)):
                    argv.extend(map(str, value))
                else:
                    argv.append(str(value))
        return argv + list(self.serve_args)

    def start(self, deadline):
        port = self.port
        if port is None:
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
        expected, launch_config = self._prepare(
            "worker-0",
            drain=self.drain,
            env=self.config.effective_env(),
            deadline=deadline,
        )
        self._port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self._launch(self._argv(launch_config, port))
        ready = launch_config.with_name("ready.json")
        while monotonic() < deadline:
            if ready.is_file():
                value = json.loads(ready.read_text(encoding="utf-8"))
                if "error" in value:
                    error = value["error"]
                    raise BoxError(error["code"], error["reason"])
                workers = value["workers"]
                group = self._owner["process_group_id"]
                pids = (self._process.pid, value["pid"], *(worker["pid"] for worker in workers))
                expected_ranks = list(
                    range(self.config.effective_engine_args()["tensor_parallel_size"])
                )
                if (
                    len(set(pids)) != len(pids)
                    or [worker["rank"] for worker in workers] != expected_ranks
                    or any(type(pid) is not int or pid <= 0 for pid in pids)
                    or group != self._process.pid
                    or any(os.getpgid(pid) != group for pid in pids)
                    or any(
                        Identity.parse(worker["identity"]) != expected
                        or worker["device"].split(":", 1)[0] != worker["device_prefix"]
                        or worker["device_sync_sequence"] < 1
                        or worker["prefix_cache_enabled"] is not self.config.prefix_caching_enabled
                        for worker in workers
                    )
                    or not self._socket.is_socket()
                ):
                    raise BoxError("in_doubt", "native readiness did not prove the owned domain")
                if self._healthy(deadline) and self._process.poll() is None:
                    self._record_startup(value, workers[0], group)
                    return expected
            if self._process.poll() is not None:
                break
            sleep(0.02)
        raise BoxError("in_doubt", "native frontend failed to prove readiness")

    def _healthy(self, deadline):
        channel = http.client.HTTPConnection(
            "127.0.0.1", self._port, timeout=min(remaining(deadline), 0.2)
        )
        try:
            channel.request("GET", "/health")
            return channel.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            channel.close()

    def isolate(self):
        if self._temporary is not None:
            Admission(self._socket.parent).isolate()

    def exchange(self, data, deadline, cancellation):
        command = Command.parse(data)
        if command.operation != "check":
            return super().exchange(data, deadline, cancellation)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.settimeout(remaining(deadline))
            channel.connect(str(self._socket))
            channel.sendall(data + b"\n")
            with channel.makefile("rb") as stream:
                reply = read_frame(stream)
                armed = decode(reply)
                if "window" not in armed:
                    return reply
                if armed["transaction_id"] != command.transaction_id:
                    raise BoxError("in_doubt", "check was armed for a different transaction")
                try:
                    result = self._workload(command, armed, cancellation)
                except TimeoutError:
                    raise
                except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError):
                    result = None
                if cancellation is not None and cancellation.is_set():
                    raise TimeoutError("Box check was cancelled")
                channel.settimeout(remaining(deadline))
                channel.sendall(
                    encode(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "transaction_id": command.transaction_id,
                            "output": result,
                            "failed": result is None,
                        }
                    )
                    + b"\n"
                )
                return read_frame(stream)

    def _workload(self, command, armed, cancellation):
        name, options = parse_workload(command, native_http=True)
        prompts = zip(options["prompts"], armed["external_ids"], strict=True)

        def request(item):
            if cancellation is not None and cancellation.is_set():
                raise TimeoutError("Box check was cancelled")
            prompt, request_id = item
            return self._post(name, prompt, request_id, options, armed["window"], command.deadline)

        if options["concurrent"]:
            with ThreadPoolExecutor(max_workers=min(len(options["prompts"]), 32)) as pool:
                outputs = list(pool.map(request, prompts))
        else:
            outputs = [request(item) for item in prompts]
        return {"outputs": outputs} if options["multi"] else outputs[0]

    def _post(self, name, prompt, request_id, options, window, deadline):
        stream = options["stream"]
        path = "/tokenize" if name == "tokenize" else "/v1/completions"
        body = {"prompt": prompt}
        if name == "generate":
            body = {
                **self.config.default_sampling_params,
                **options["sampling_params"],
                **body,
                "stream": stream,
                "request_id": request_id,
                "return_token_ids": True,
                "n": 1,
            }
        channel = http.client.HTTPConnection("127.0.0.1", self._port, timeout=remaining(deadline))
        try:
            channel.request(
                "POST",
                path,
                json.dumps(body),
                {
                    "Content-Type": "application/json",
                    WINDOW_HEADER.decode(): window,
                },
            )
            with channel.getresponse() as response:
                if response.status != 200:
                    raise http.client.HTTPException(f"native workload returned {response.status}")
                if stream:
                    identity, tokens, text = _completion_stream(response, deadline)
                else:
                    value = json.loads(response.read(MAX_MESSAGE_BYTES + 1))
                    if name == "tokenize":
                        identity, tokens, text = None, value["tokens"], ""
                    else:
                        (choice,) = value["choices"]
                        identity, tokens, text = value["id"], choice["token_ids"], choice["text"]
            return {
                "external_id": request_id,
                "internal_id": identity,
                "token_ids": tokens,
                "text": text,
            }
        finally:
            channel.close()


def _completion_stream(response, deadline):
    identity, tokens, texts, finished = None, [], [], False
    while remaining(deadline):
        line = response.readline(MAX_MESSAGE_BYTES + 1)
        if not line or len(line) > MAX_MESSAGE_BYTES:
            break
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            if finished and identity is not None:
                return identity, tokens, "".join(texts)
            break
        frame = json.loads(payload)
        if "error" in frame or (identity is not None and frame["id"] != identity):
            break
        identity = frame["id"]
        for choice in frame["choices"]:
            texts.append(choice["text"])
            tokens.extend(choice.get("token_ids") or ())
            finished |= choice.get("finish_reason") is not None
    raise http.client.HTTPException("native completion stream did not finish")
