"""Schedule Box control jobs on the native vLLM EngineCore thread."""

from __future__ import annotations

import os
import sys
from concurrent.futures import Future
from importlib.abc import Loader, MetaPathFinder
from time import monotonic

_MODULE = "vllm.v1.engine.core"
_JOB = object()
SOCKET_ENV = "INFERRSI_BOX_SOCKET"


def remaining(deadline: float) -> float:
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError("Box operation expired")
    return seconds


def in_loop(core, action, *, deadline, drain=None):
    future = Future()
    core.input_queue.put_nowait((_JOB, (future, action, drain)))
    try:
        return future.result(timeout=remaining(deadline))
    except TimeoutError:
        future.cancel()
        raise


def _run(job):
    future, action, _ = job
    if future.set_running_or_notify_cancel():
        try:
            future.set_result(action())
        except BaseException as exc:
            future.set_exception(exc)
            if not isinstance(exc, Exception):
                raise


def _ready(core, job):
    future, _, drain = job
    return future.cancelled() or (
        drain is None
        or (
            not core.batch_queue
            and (drain != "quiesce" or not core.scheduler.has_unfinished_requests())
        )
    )


def _patch(module):
    cls = module.EngineCoreProc
    if cls.__dict__.get("_inferrsi_box_hook"):
        return
    loop = cls.run_busy_loop
    handle = cls._handle_client_request
    step = cls._process_engine_step

    def run_busy_loop(self):
        path = os.environ.get(SOCKET_ENV)
        if path:
            from .host import EngineCoreHost

            self._inferrsi_box_job = None
            with EngineCoreHost(self, path).serve():
                return loop(self)
        return loop(self)

    def handle_request(self, request_type, request):
        if request_type is not _JOB:
            return handle(self, request_type, request)
        if _ready(self, request):
            _run(request)
        else:
            self._inferrsi_box_job = request

    def engine_step(self):
        job = getattr(self, "_inferrsi_box_job", None)
        if job is None:
            return step(self)
        if not _ready(self, job):
            if job[2] == "quiesce":
                result = step(self)
            else:
                previous = vars(self.scheduler).get("has_requests")
                self.scheduler.has_requests = lambda: False
                try:
                    result = step(self)
                finally:
                    if previous is None:
                        del self.scheduler.has_requests
                    else:
                        self.scheduler.has_requests = previous
            if not _ready(self, job):
                return result
            self._inferrsi_box_job = None
            _run(job)
            return result
        self._inferrsi_box_job = None
        _run(job)
        return step(self)

    cls._handle_client_request = handle_request
    cls._process_engine_step = engine_step
    cls.run_busy_loop = run_busy_loop
    cls._inferrsi_box_hook = True


class _Loader(Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        _patch(module)

    def __getattr__(self, name):
        return getattr(self.original, name)


class _AfterImport(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
                return spec
        return None


def install():
    if not os.environ.get(SOCKET_ENV):
        return
    module = sys.modules.get(_MODULE)
    if module is not None:
        _patch(module)
    elif not any(isinstance(finder, _AfterImport) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AfterImport())
