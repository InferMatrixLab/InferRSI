"""Task-owned measurements with a private request ledger and synthetic Top-5 predictions."""

import json
import os
import sys
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit

from inferrsi.harness.evaluator._s4_matrix import matrix

context = json.loads(Path(os.environ["INFERRSI_S4_CONTEXT"]).read_text())
endpoint = urlsplit(json.loads(Path(sys.argv[-2]).read_text())["endpoint"])
binding = context["binding"]
rows = []
box_requests = []
stage = os.environ.get("INFERRSI_BOX_STAGE")
cases = matrix(context["profile"])
for case in cases:
    connection = HTTPConnection(endpoint.hostname, endpoint.port, timeout=3)
    try:
        headers = {"X-Box-Stage": stage} if stage else {}
        connection.request("GET", "/" + sys.argv[1], headers=headers)
        payload = json.loads(connection.getresponse().read())
    finally:
        connection.close()
    if sys.argv[1] == "infer":
        latency = payload["latency"]
        chosen = payload["value"]
    else:
        assert payload["binding"] == binding
        latency = payload["scenarios"]["a"]["latency"]
        chosen = int(latency == 70)
    request_id = f"{binding['run_id']}-{context['repetition']}-{case.ordinal}"
    if stage:
        box_requests.append(payload["box_request"])
        request_id = box_requests[-1]["request_id"]
    row = {
        "ordinal": case.ordinal, "kind": case.kind, "top_k": context["top_k"],
        "input_tokens": case.input_tokens, "output_tokens": case.output_tokens,
        "request_id": request_id,
    }
    if case.ordinal in context["selected"]:
        top = [[t, -2] for t in range(5)]
        step = [chosen, top]
        if latency == 79:
            # Retain the dropped anchor ID from the same prediction.
            anchor = context["anchor_ids"][str(case.ordinal)]
            assert anchor == [list(range(5))] * case.output_tokens
            top[-1] = [5, -2]
            step.append([[4, -2]])
        elif latency == 75:
            top[-1][1] = -3
        row["sample"] = [step] * case.output_tokens
    rows.append(row)
rate = 200 - latency
result = {
    "binding": binding, "status": "completed", "request_ids": [r["request_id"] for r in rows],
    **({"box_requests": box_requests} if stage else {}),
    "scenarios": {"text": {
        "workload": context["profile"], "requests": len(rows), "successes": len(rows),
        "geomean_e2e_rate": rate, "units": {"a": "1/s"},
        **{case.kind: {"e2e": 1000 / rate} for case in cases},
    }},
}
Path(context["ledger"]).write_text(json.dumps({
    "binding": binding, "requests": rows, "scenarios": result["scenarios"],
    "repetition": context["repetition"],
}))
Path(sys.argv[-1]).write_text(json.dumps(result))
