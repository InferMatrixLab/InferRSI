"""Synthetic S4 client for the CPU service campaign, with one HTTP call per matrix row."""

import json
import math
import os
import sys
import time
from http.client import HTTPConnection
from pathlib import Path
from threading import Barrier
from urllib.parse import urlsplit
from uuid import uuid4

from inferrsi.harness.executor.serving.s4 import measure

endpoint = urlsplit(json.loads(Path(sys.argv[-2]).read_text())["endpoint"])
decode_pair = Barrier(2, timeout=3)


def send(request, top_k, emit):
    started = time.monotonic()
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
    if latency == 100:
        time.sleep(max(0, 0.014 - (time.monotonic() - started)))
    if latency == 500:
        time.sleep(0.060)
    if latency in (70, 71) and "measure-004" in os.environ["INFERRSI_S4_CONTEXT"]:
        time.sleep(0.095)
    top = [[i, math.log(v)] for i, v in enumerate([0.6, 0.2, 0.1, 0.06, 0.04])]
    if latency == 70:
        top[0][1] = math.log(0.45)
    for step in range(request.output_tokens):
        if request.kind == "D" and step < 4:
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


measure(sys.argv[-1], send)
