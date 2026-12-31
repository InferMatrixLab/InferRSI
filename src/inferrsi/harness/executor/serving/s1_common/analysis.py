import json
import subprocess
import sys
import time

from . import _graph_worker


def diff(parent, candidate, entrypoint=None, contiguous_is_noop=False, traces=None, *,
         deadline=None, registration=None, callbacks=(), retained_ops=()):
    args = (parent, candidate, entrypoint, contiguous_is_noop, traces, registration, callbacks,
            retained_ops)
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError
    if deadline is None or sum(map(len, args[:2])) <= 4096:
        return _graph_worker.changed_ops(*args)
    payload = json.dumps(args, ensure_ascii=False).encode()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", _graph_worker.__file__],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=remaining,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("Source analysis failed") from exc
    return json.loads(result.stdout)
