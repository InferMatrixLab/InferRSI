"""Retained S4 client for a local vLLM V1 /v1/completions service."""

import json
import os
import sys
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

from inferrsi.harness.evaluator._s4_matrix import check_work, matrix
from inferrsi.harness.executor.serving.s4 import diagnostic_load, measure


def validate_inputs(profile, prompts):
    """Verify the frozen token lengths and the four independent prefix pairs."""
    if profile == "media" or not isinstance(prompts, list):
        raise ValueError("Expected a text S4 workload")
    prefixes = set()
    for req, ids in zip(matrix(profile), prompts, strict=True):
        if (not isinstance(ids, list) or len(ids) != req.input_tokens
                or any(type(i) is not int or i < 0 for i in ids)):
            raise ValueError(f"Invalid prompt {req.ordinal}")
        if req.kind == "P":
            first, prefix = prompts[req.ordinal - 3], req.prefix_tokens
            if first[:prefix] != ids[:prefix] or first[prefix] == ids[prefix]:
                raise ValueError("Incorrect shared prefix boundary")
            prefixes.add(tuple(ids[:prefix]))
    if len(prefixes) != 4:
        raise ValueError("Repeated S4 prefix")
    if len({tuple(row) for row in prompts}) != len(prompts):
        raise ValueError("Repeated S4 prompt")


def consume(response, request_id, prompt, output_tokens, top_k, emit):
    """Require one ordered stream, including a terminal usage receipt before [DONE]."""
    count = 0
    seen_prompt = finished = False
    usage = None
    for line in response:
        if not line.strip():
            continue
        if not line.startswith(b"data: "):
            raise ValueError("Malformed completion stream")
        event = line[6:].strip()
        if event == b"[DONE]":
            if (finished and count == output_tokens and usage is not None
                    and usage["prompt_tokens"] == len(prompt)
                    and usage["completion_tokens"] == count):
                return
            break
        item = json.loads(event)
        if item["id"] != "cmpl-" + request_id or usage is not None:
            raise ValueError("Foreign or duplicate completion")
        if not item["choices"] and finished:
            usage = item["usage"]
            continue
        choice, = item["choices"]
        if finished or choice["index"] != 0:
            raise ValueError("Unexpected completion choice")
        if not seen_prompt:
            if choice["prompt_token_ids"] != prompt:
                raise ValueError("Prompt changed in transit")
            seen_prompt = True
        tokens = choice["token_ids"]
        if top_k and tokens:
            scores = choice["logprobs"]
            for token, label, logprob, top in zip(
                tokens, scores["tokens"], scores["token_logprobs"], scores["top_logprobs"],
                strict=True,
            ):
                if label != f"token_id:{token}" or top[label] != logprob:
                    raise ValueError("Committed token does not match its probability")
                if any(not k.startswith("token_id:") for k in top):
                    raise ValueError("Missing token IDs in Top-K")
                pairs = [[int(k.removeprefix("token_id:")), v] for k, v in top.items()]
                emit(token, pairs)
        else:
            for token in tokens:
                emit(token)
        count += len(tokens)
        if choice.get("finish_reason") is not None:
            if choice["finish_reason"] != "length":
                raise ValueError("Unexpected generation stop")
            finished = True
    raise ValueError("Incomplete S4 completion stream")


def run(receipt, result, workload):
    diagnostic = "INFERRSI_S4_DIAGNOSTIC" in os.environ
    if diagnostic:
        scope = {"binding": json.loads(Path(os.environ["INFERRSI_ATTEMPT_REQUEST"]).read_text())}
    elif "INFERRSI_S4_LOAD" in os.environ:
        scope = json.loads(os.environ["INFERRSI_S4_LOAD"])
    else:
        scope = json.loads(Path(os.environ["INFERRSI_S4_CONTEXT"]).read_text())
    isolated = diagnostic or "isolated_mixed" in scope
    target = urlsplit(json.loads(receipt.read_text())["endpoint"])
    if (target.scheme != "http" or target.hostname not in {"localhost", "127.0.0.1", "::1"}
            or target.path not in ("", "/") or target.query or target.fragment):
        raise ValueError("Expected a local vLLM endpoint")
    if not isolated:
        prompts = workload["prompts"]
        validate_inputs(scope["config"]["profile"], prompts)
    profile = scope["binding"].get("effective_config", {}).get("hardware_profile")
    if profile is not None and workload["model"] != profile["served_model_name"]:
        raise ValueError("Workload model differs from the frozen hardware profile")
    telemetry = Path(os.environ["S4_VLLM_TELEMETRY"])
    # Only intended prefix hits share a salt.
    salt = uuid4().hex

    def send(request, top_k, emit):
        key = uuid4().hex
        if isolated:
            prompt = list(request.token_ids)
            cache_salt = salt if request.kind in ("prime", "P") else key
        else:
            prompt = prompts[request.ordinal - 1]
            cache_salt = f"{salt}-{request.group}" if request.prefix_tokens else key
        payload = {
            "model": workload["model"], "request_id": key, "prompt": prompt,
            "max_tokens": request.output_tokens, "ignore_eos": True, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True},
            "logprobs": top_k or None, "return_tokens_as_token_ids": True,
            "return_token_ids": True,
            "cache_salt": cache_salt,
        }
        connection = HTTPConnection(target.hostname, target.port)
        try:
            connection.request("POST", "/v1/completions", json.dumps(payload),
                               {"Content-Type": "application/json", "X-Request-Id": key})
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError(f"vLLM completion failed with HTTP {response.status}")
            consume(response, key, prompt, request.output_tokens, top_k, emit)
        finally:
            connection.close()
        path = telemetry / f"{key}.json"
        facts = json.loads(path.read_text())
        path.unlink()
        launch = facts.pop("launch")
        binding = scope["binding"]
        # The resident service keeps the original launch binding. Box verifies its
        # current patch and stage separately before this attempt can settle.
        if "INFERRSI_BOX_STAGE" in os.environ:
            same_service = all(launch[k] == binding[k]
                               for k in ("service_id", "conditions", "effective_config"))
        else:
            same_service = launch == binding
        if (not same_service or facts["request_id"] != key
                or facts.pop("preemptions") != 0
                or (request.kind != "P" and facts["cached_tokens"] != 0)
                or facts.pop("output_tokens") != request.output_tokens):
            raise ValueError("Incompatible S4 engine telemetry")
        if diagnostic and request.kind != "prime":
            check_work(request, {**facts, "output_tokens": request.output_tokens}, top_k)
        return {**facts, "binding": binding}

    def prepare(kind, prefix):
        nonlocal salt
        connection = HTTPConnection(target.hostname, target.port)
        try:
            connection.request("POST", "/reset_prefix_cache?reset_running_requests=false")
            response = connection.getresponse()
            if response.status != 200 or json.loads(response.read()).get("success") is not True:
                raise ValueError("Unconfirmed prefix cache reset")
        finally:
            connection.close()
        salt = uuid4().hex
        boundary = {"binding": scope["binding"], "reset": True, "primed_tokens": len(prefix)}
        if prefix:
            prime = SimpleNamespace(kind="prime", token_ids=prefix, output_tokens=2)
            facts = send(prime, 0, lambda *_: None)
            if kind != "P" or facts["input_tokens"] != len(prefix):
                raise ValueError("Invalid isolated prefix prime")
            boundary["request_id"] = facts["request_id"]
        return boundary

    if diagnostic:
        receipt = diagnostic_load(prepare, lambda req: send(req, 0, lambda *_: None))
        result.write_text(json.dumps({
            "binding": scope["binding"], "status": "completed", "s4_diagnostic": receipt,
            "window": json.loads(os.environ["INFERRSI_PROFILE_WINDOW"]),
            "workload": os.environ["INFERRSI_PROFILE_WORKLOAD"],
        }))
    elif isolated:
        measure(result, send, prepare=prepare)
    else:
        measure(result, send)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()))
