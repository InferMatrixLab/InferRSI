"""Synthetic S4 client for the CPU service campaign, with one HTTP call per matrix row."""

import json
import math
import os
import sys
from http.client import HTTPConnection
from itertools import count
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

from inferrsi.harness.executor.serving import s4

endpoint = urlsplit(json.loads(Path(sys.argv[-2]).read_text())["endpoint"])
scope = json.loads(Path(os.environ["INFERRSI_S4_CONTEXT"]).read_text())
launch_offset_us = 100 if scope["binding"]["attempt_id"].endswith("-a2") else 0
decode_pair = Barrier(2, timeout=3)
peers = Barrier(2, timeout=3)
ticks = count()
elapsed_ns = 0


def advance(latency):
    global elapsed_ns
    if peers.wait() == 0:
        if latency in (70, 71) and scope["repetition"] == 4:
            latency = 500
        elapsed_ns += (latency * 100 + launch_offset_us + scope["repetition"]) * 1000
    peers.wait()


def send(request, top_k, emit):
    connection = HTTPConnection(endpoint.hostname, endpoint.port, timeout=3)
    request_id = uuid4().hex
    try:
        connection.request("GET", "/measure", headers={"X-Request-ID": request_id})
        payload = json.loads(connection.getresponse().read())
    finally:
        connection.close()
    latency = payload["scenarios"]["a"]["latency"]
    if latency == 61:
        payload["binding"]["service_id"] = "another-service"
    full_wave = latency not in (60, 61) and not (latency == 70 and scope["enforce"])
    if full_wave and request.ordinal > 1:
        advance(latency)
    top = [[i, math.log(v)] for i, v in enumerate([0.6, 0.2, 0.1, 0.06, 0.04])]
    if latency == 70:
        top[0][1] = math.log(0.45)
    second_decoder = request.kind == "D" and request.ordinal % 2 == 1
    handoff = 5 if second_decoder else 1
    for step in range(request.output_tokens):
        if full_wave and step == handoff and request.ordinal < scope["scenario"]["requests"]:
            advance(latency)
        if request.kind == "D" and 1 <= step <= 4:
            decode_pair.wait()
        emit(0, top if top_k else None)
    return {
        "binding": payload["binding"],
        "request_id": request_id,
        "input_tokens": request.input_tokens - int(latency == 60),
        "top_k": top_k,
        "cached_tokens": request.prefix_tokens if request.kind == "P" else 0,
        **({"media": request.media, "media_tokens": 64, "media_owner": request.ordinal}
           if request.media else {}),
        "chunks": 2,
        "kv_tokens": request.input_tokens,
        "overlap_steps": 4,
    }


s4.time = SimpleNamespace(monotonic_ns=lambda: elapsed_ns + next(ticks))
s4.measure(sys.argv[-1], send)
