"""Loopback-only S4 adapter. Scale a synthetic clock to keep slowdown tests deterministic."""

import json
import math
import os
import sys
import time
from http.client import HTTPConnection
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

from inferrsi.harness.executor.serving import _isolated, s4

endpoint = urlsplit(json.loads(Path(sys.argv[-2]).read_text())["endpoint"])
result = Path(sys.argv[-1])
profile = sys.argv[1] == "profile"
clock = 0
clock_lock = Lock()
decode_pair = Barrier(2, timeout=3)
scale = 1


def call(path):
    client = HTTPConnection(endpoint.hostname, endpoint.port, timeout=3)
    try:
        client.request("GET", "/" + path)
        return json.loads(client.getresponse().read())
    finally:
        client.close()


def prepare(kind, prefix):
    global scale
    assert len(prefix) == (1024 if kind == "P" else 0)
    payload = call("measure")
    speed = payload["scenarios"]["a"]["latency"]
    scale = (1 if speed == 100 else 0.1 if kind == "S" else 10 if kind == "X" else 3)
    return {"binding": payload["binding"], "request_id": uuid4().hex, "reset": True,
            "primed_tokens": len(prefix)}


def send(request, top_k=0, emit=None):
    assert len(request.token_ids) == request.input_tokens
    assert (request.token_ids[0] >= 30000) == profile
    payload = call("measure")
    if profile:
        return
    top = [[i, math.log(v)] for i, v in enumerate([0.6, 0.2, 0.1, 0.06, 0.04])]
    # Pair the six scored decodes per window. A trailing guard has no guaranteed peer.
    paired = request.kind == "D" and request.token_ids[0] < first_guard
    if not paired:
        time.sleep(0.001)
    overlap_steps = 0
    for step in range(request.output_tokens):
        if paired and 1 <= step <= 4:
            decode_pair.wait()
            overlap_steps += 1
        emit(0, top if top_k else None)
    return {
        "binding": payload["binding"], "request_id": uuid4().hex,
        "input_tokens": request.input_tokens, "top_k": top_k,
        "cached_tokens": request.prefix_tokens if request.kind == "P" else 0,
        "chunks": 2, "kv_tokens": request.input_tokens, "overlap_steps": overlap_steps,
    }


def tick():
    global clock
    with clock_lock:
        clock += int(400000 * scale)
        return clock


if profile:
    assert "INFERRSI_S4_CONTEXT" not in os.environ
    diagnostic = s4.diagnostic_load(prepare, send)
    result.write_text(json.dumps({**call("profile"), "s4_diagnostic": diagnostic}))
else:
    assert "INFERRSI_S4_DIAGNOSTIC" not in os.environ
    first_guard = int(sys.argv[2])
    _isolated.time = SimpleNamespace(monotonic_ns=tick)
    s4.measure(result, send, prepare=prepare)
