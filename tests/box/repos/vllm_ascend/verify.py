"""Independent native HTTP verifier. Run inside the authorized owned test container."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.repos.vllm_ascend import VllmAscendConfig
from inferrsi.harness.executor.local_process import supervised_service

MODULE = "vllm_ascend.worker.v2.model_runner"
TARGET = "NPUModelRunner.sample"
WITNESS = f"{MODULE}:{TARGET}"
PROMPTS = ("The capital of France is", "The largest planet in the solar system is")
SAMPLING = {"temperature": 0.0, "max_tokens": 8, "ignore_eos": True}
ENGINE_ARGS = {
    "dtype": "bfloat16",
    "enforce_eager": True,
    "max_model_len": 512,
    "max_num_batched_tokens": 512,
    "max_num_seqs": 1,
    "gpu_memory_utilization": 0.2,
    "enable_prefix_caching": True,
    "seed": 1024,
}
COLD_ARGS = (
    "--host",
    "127.0.0.1",
    "--port",
    "8064",
    "--distributed-executor-backend",
    "mp",
    "--dtype",
    "bfloat16",
    "--enforce-eager",
    "--max-model-len",
    "512",
    "--max-num-batched-tokens",
    "512",
    "--max-num-seqs",
    "1",
    "--gpu-memory-utilization",
    "0.2",
    "--enable-prefix-caching",
    "--seed",
    "1024",
    "--compilation-config",
    '{"mode":0,"cudagraph_mode":"NONE"}',
    "--additional-config",
    '{"ascend_compilation_config":{"enable_npugraph_ex":false}}',
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def ok(receipt):
    require(
        receipt["code"] == "ok",
        f"{receipt['operation']}: {receipt['code']} {receipt['details'].get('reason')}",
    )
    return receipt["details"]


def request(base, path, payload=None, *, opened=None, first=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        response = urlopen(req, timeout=150)
    except HTTPError as error:
        return {"status": error.code, "error": error.read().decode(errors="replace")[:512]}
    with response:
        if opened:
            opened.set()
        if payload is None or not payload.get("stream"):
            body = response.read()
            result = (
                json.loads(body)
                if body and "application/json" in response.headers.get("Content-Type", "")
                else None
            )
            return {"status": response.status, "response": result}
        require(
            "text/event-stream" in response.headers.get("Content-Type", ""),
            "expected SSE media type",
        )
        tokens, text, chunks, finished, done = [], [], 0, False, False
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            item = json.loads(data)
            for choice in item["choices"]:
                chunk_tokens = choice.get("token_ids") or []
                if chunk_tokens and first:
                    first.set()
                tokens.extend(chunk_tokens)
                text.append(choice.get("text", ""))
                finished |= choice.get("finish_reason") is not None
                chunks += 1
        require(
            done and finished and chunks > 1, "SSE did not contain complete multi-chunk generation"
        )
        return {
            "status": response.status,
            "token_ids": tokens,
            "text": "".join(text),
            "chunks": chunks,
        }


def output(result):
    require(result["status"] == 200, f"HTTP response was {result['status']}")
    choice = result.get("response", {}).get("choices", [{}])[0] if "response" in result else result
    require(
        choice.get("token_ids") and isinstance(choice.get("text"), str), "no exact output token IDs"
    )
    return {key: choice[key] for key in ("token_ids", "text")}


def completion(base, model, prompt, *, stream=False, max_tokens=8, **kwargs):
    payload = {
        "model": model,
        "prompt": prompt,
        **SAMPLING,
        "max_tokens": max_tokens,
        "stream": stream,
        "return_token_ids": True,
    }
    return request(base, "/v1/completions", payload, **kwargs)


def checks(box, evidence, name, *, stream=False, tokenize=False, observe=True):
    kind = "tokenize" if tokenize else "generate"
    params = (
        {"prompt": PROMPTS[0]}
        if tokenize
        else {
            "prompts": list(PROMPTS),
            "concurrent": True,
            "stream": stream,
            "sampling_params": SAMPLING,
        }
    )
    if observe:
        params["observe_targets"] = [WITNESS]
    result = box.check(kind, params)
    evidence[name] = result
    details = ok(result)
    require(box.accept_evidence(result), f"{name} is not bound to active identity")
    if observe:
        calls = details["witnesses"][WITNESS]["calls"]
        require(calls == 0 if tokenize else calls > 0, f"{name}: unexpected AST calls {calls}")
    if tokenize:
        return result
    outputs = details["output"]["outputs"]
    require(len(outputs) == len(PROMPTS), f"{name}: concurrent check lost a prompt")
    return [{key: item[key] for key in ("token_ids", "text")} for item in outputs]


def variant(source, *, zero):
    tree = ast.parse(source)
    (runner,) = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner"
    ]
    (method,) = [
        node for node in runner.body if isinstance(node, ast.FunctionDef) and node.name == "sample"
    ]
    (selected,) = [
        stmt
        for stmt in ast.walk(method)
        if isinstance(stmt, ast.Return)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == "super().sample"
        and stmt.value.args
        and ast.unparse(stmt.value.args[0]) == "hidden_states"
    ]
    if zero:
        selected.value.args[0] = ast.parse("hidden_states * 0", mode="eval").body
    lines = source.splitlines(keepends=True)
    indent = " " * selected.col_offset
    lines[selected.lineno - 1 : selected.end_lineno] = [
        f"{indent}result = {ast.unparse(selected.value)}\n",
        f"{indent}return result\n",
    ]
    return "".join(lines)


def patch(box, name, src, new):
    ident = box.identity
    return PatchSpec(
        name, MODULE, ident.instance_id, ident.generation, src["source_hash"], (TARGET,), new
    )


def launch(out, argv, count):
    return supervised_service(
        argv, out, os.environ.copy(), out / f"service-{count}", {"kind": "box-914-independent"}
    )


@contextmanager
def managed(args, evidence):
    from inferrsi.box.repos.vllm_common import NativeHttpVllmLab

    class DelayedLab(NativeHttpVllmLab):
        delay_next_receipt = False

        def exchange(self, data, deadline, cancellation):
            reply = super().exchange(data, deadline, cancellation)
            if self.delay_next_receipt:
                self.delay_next_receipt = False
                sleep(max(0, deadline - monotonic()) + 0.05)
            return reply

    model_config = VllmAscendConfig(
        model=args.model,
        engine_args=ENGINE_ARGS,
        default_sampling_params=SAMPLING,
        use_v2_model_runner=True,
    )
    lab = DelayedLab(model_config, args.lease, lambda arg, n: launch(args.output, arg, n))
    box = None
    try:
        box = Box(lab, timeout=args.deadline)
        evidence["startup"] = lab.startup
        yield box, lab
    finally:
        cleaned = box.close() if box else lab.cleanup(monotonic() + args.deadline)
        evidence["final_cleanup"] = lab.cleanup_proof
        require(
            cleaned and lab.cleanup_proof["domain_empty"], "owned process domain survived shutdown"
        )


def on_sse_switch(args, lab, change, evidence, name, *, old_tokens):
    base = lab.base_url
    first, queued = Event(), Event()
    with ThreadPoolExecutor(max_workers=4) as pool:
        active = pool.submit(
            completion, base, args.model, PROMPTS[0], stream=True, max_tokens=128, first=first
        )
        require(first.wait(100), f"{name}: initial stream had no token")
        waiting = pool.submit(
            completion, base, args.model, PROMPTS[1], stream=True, max_tokens=96, opened=queued
        )
        require(queued.wait(25), f"{name}: second stream was not admitted")
        require(not active.done() and not waiting.done(), f"{name}: no in-flight/queued overlap")
        mutation = pool.submit(change)
        statuses = []
        while not mutation.done():
            if lab.is_paused(monotonic() + 5):
                admitted = completion(base, args.model, "probe", max_tokens=1)
                statuses.append(admitted["status"])
                if admitted["status"] == 503:
                    break
            sleep(0.01)
        old = [active.result(), waiting.result()]
        result = mutation.result()
    evidence[name] = {"old": old, "new_admission_statuses": statuses, "mutation": result}
    ok(result)
    for trial, tokens in zip(old, old_tokens, strict=True):
        require(output(trial)["token_ids"] == tokens, f"{name}: admitted stream changed activation")
    require(503 in statuses, f"{name}: never observed new admission closed")
    output(completion(base, args.model, PROMPTS[0]))


def hot(args, evidence):
    with managed(args, evidence) as (box, lab):
        base = lab.base_url
        ready = {p: request(base, p)["status"] for p in ("/health", "/metrics", "/v1/models")}
        control_routes = (
            "/pause",
            "/resume",
            "/reset_prefix_cache",
            "/collective_rpc",
            "/scale_elastic_ep",
            "/v1/load_lora_adapter",
            "/inference/v1/abort_requests",
        )
        for path in control_routes:
            ready[path] = request(base, path, {})["status"]
        evidence["http_routes"] = ready
        require(
            all(ready[path] == 200 for path in ("/health", "/metrics", "/v1/models")),
            "native read routes unavailable",
        )
        require(
            all(ready[path] in (403, 404, 405) for path in control_routes),
            "public control route admitted",
        )
        evidence["native_chat"] = request(
            base,
            "/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": "Give one greeting."}],
                "temperature": 0.0,
                "max_tokens": 8,
            },
        )
        require(evidence["native_chat"]["status"] == 200, "native chat route unavailable")
        src = ok(box.source(MODULE))
        parent = [output(completion(base, args.model, p)) for p in PROMPTS]
        require(
            all(item["token_ids"] != [0] * 8 for item in parent),
            "parent is indistinguishable from visible patch",
        )
        evidence["parent"] = parent
        parent_long_tokens = [
            output(completion(base, args.model, p, max_tokens=n))["token_ids"]
            for p, n in zip(PROMPTS, (128, 96), strict=True)
        ]
        visible_long_tokens = [[0] * 128, [0] * 96]
        evidence["parent_source_hash"] = src["source_hash"]
        state = variant(src["source"], zero=False)
        visible = variant(src["source"], zero=True)
        (args.output / "candidate.py").write_text(visible)
        evidence["candidate_sha256"] = hashlib.sha256(visible.encode()).hexdigest()

        evidence["bad_syntax"] = box.install(patch(box, "bad-syntax", src, "def broken("))
        evidence["stale_base"] = box.install(
            replace(patch(box, "stale-base", src, state), base_hash="0" * 64)
        )
        require(
            evidence["bad_syntax"]["code"] == "restart_required"
            and evidence["stale_base"]["code"] == "base_mismatch"
            and not box.isolated,
            "recoverable preflight fault isolated or settled",
        )
        require(
            output(completion(base, args.model, PROMPTS[0])) == parent[0],
            "preflight changed output",
        )
        evidence["equivalent_install"] = box.install(patch(box, "equivalent", src, state))
        ok(evidence["equivalent_install"])
        require(
            checks(box, evidence, "equivalent_check", stream=True) == parent,
            "equivalent candidate changed output",
        )
        ok(box.uninstall())
        src = ok(box.source(MODULE))

        on_sse_switch(
            args,
            lab,
            lambda: box.install(patch(box, "visible", src, visible)),
            evidence,
            "concurrent_install",
            old_tokens=parent_long_tokens,
        )
        candidate = [output(completion(base, args.model, p)) for p in PROMPTS]
        require(
            all(item["token_ids"] == [0] * 8 for item in candidate),
            "visible candidate did not generate expected tokens",
        )
        evidence["candidate"] = candidate
        require(
            checks(box, evidence, "candidate_check", stream=True) == candidate,
            "HTTP check disagrees with native HTTP",
        )
        tokenize = checks(box, evidence, "candidate_zero_witness", tokenize=True)
        on_sse_switch(
            args,
            lab,
            lambda: box.reset("state"),
            evidence,
            "concurrent_reset",
            old_tokens=visible_long_tokens,
        )
        require(not box.accept_evidence(tokenize), "state reset admitted prior activation evidence")
        require(
            output(completion(base, args.model, PROMPTS[0])) == candidate[0],
            "reset changed active code",
        )
        on_sse_switch(
            args,
            lab,
            box.uninstall,
            evidence,
            "concurrent_uninstall",
            old_tokens=visible_long_tokens,
        )
        require(
            [output(completion(base, args.model, p)) for p in PROMPTS] == parent,
            "rollback did not restore parent",
        )
        require(
            ok(box.source(MODULE))["source_hash"] == src["source_hash"],
            "rollback returned a different source hash",
        )

        pre_fault = box.check("tokenize", {"prompt": PROMPTS[0]})
        ok(pre_fault)
        require(box.accept_evidence(pre_fault), "pre-fault evidence is not authentic")
        old_identity = box.identity
        spec = patch(box, "late-install", src, visible)
        lab.delay_next_receipt = True
        evidence["late_install"] = box.install(spec)
        evidence["late_diagnostics"] = list(box.diagnostics)
        require(
            evidence["late_install"]["code"] == "in_doubt" and box.isolated,
            "committed late reply failed to isolate",
        )
        require(
            any(
                e["reason"] == "late_receipt" and e.get("phase") == "committed"
                for e in box.diagnostics
            ),
            "missing late committed receipt diagnostic",
        )
        require(not box.accept_evidence(pre_fault), "isolated box admitted old evidence")
        try:
            isolated = completion(base, args.model, PROMPTS[0])
            require(
                isolated["status"] in (503, 410),
                "isolated process kept serving successful HTTP inference",
            )
            evidence["isolated_http"] = isolated
        except OSError as exc:
            evidence["isolated_http"] = {"connection_error": type(exc).__name__}
        evidence["respawn"] = box.reset("respawn")
        evidence["old_cleanup"] = lab.cleanup_proof
        ok(evidence["respawn"])
        require(
            evidence["old_cleanup"]["domain_empty"]
            and box.identity.instance_id != old_identity.instance_id,
            "respawn did not prove old domain empty and new instance",
        )
        require(not box.accept_evidence(pre_fault), "respawn admitted old evidence")
        require(
            [output(completion(lab.base_url, args.model, p)) for p in PROMPTS] == parent,
            "respawn output differs from parent",
        )


def cold(args, evidence):
    reference = (
        json.loads(Path("/reference/evidence.json").read_text())
        if args.arm != "cold-bootstrap"
        else None
    )
    base = "http://127.0.0.1:8064"
    env = os.environ.copy()
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["VLLM_SERVER_DEV_MODE"] = "0"
    env.pop("INFERRSI_BOX_SOCKET", None)
    with supervised_service(
        ["vllm", "serve", args.model, *COLD_ARGS],
        args.output,
        env,
        args.output / "cold-service",
        {"kind": f"box-914-{args.arm}"},
    ) as (proc, proof):
        deadline = monotonic() + args.deadline
        while monotonic() < deadline and proc.poll() is None:
            try:
                if request(base, "/health")["status"] == 200:
                    break
            except OSError:
                pass
            sleep(0.25)
        else:
            raise RuntimeError("independent cold native server failed health")
        observed_source_hash = hashlib.sha256(
            Path(find_spec(MODULE).origin).read_bytes()
        ).hexdigest()
        evidence["source_sha256"] = observed_source_hash
        evidence["observed"] = [output(completion(base, args.model, p)) for p in PROMPTS]
        if reference:
            expected_source_hash = (
                reference["candidate_sha256"]
                if args.arm == "cold-candidate"
                else reference["parent_source_hash"]
            )
            require(
                observed_source_hash == expected_source_hash,
                "cold launch source bytes do not match selected arm",
            )
            reference_key = "candidate" if args.arm == "cold-candidate" else "parent"
            require(
                evidence["observed"] == reference[reference_key],
                f"{args.arm}: cold token/text mismatch",
            )
    evidence["final_cleanup"] = proof
    require(proof["domain_empty"], "cold server process group survived")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("hot", "cold-bootstrap", "cold-parent", "cold-candidate"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lease", required=True)
    parser.add_argument("--deadline", type=float, default=240)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {"arm": args.arm, "deadline": args.deadline}
    try:
        (hot if args.arm == "hot" else cold)(args, evidence)
        evidence["complete"] = True
    except Exception as exc:
        evidence["failure"] = {"class": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        (args.output / "evidence.json").write_text(
            json.dumps(evidence, sort_keys=True, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
