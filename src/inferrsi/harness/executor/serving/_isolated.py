"""Trusted client for S4 homogeneous mixed measurements and separate diagnostic inputs."""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from ...evaluator import _s4_diagnostic as diagnostic
from ...evaluator import _s4_isolated as isolated
from ...evaluator import _s4_matrix as matrix
from ...evaluator import _s4_precision as precision
from ...evaluator import mixed
from ...records.atomic_json import atomic_write_json


@dataclass(frozen=True)
class Input(matrix.Request):
    token_ids: tuple


def prepare_inputs(protocol, performance, diagnostic):
    """Stage two distinct pre-tokenized source texts before freezing a campaign."""
    for name, tokens in ((isolated.FORMAL, performance), (isolated.DIAGNOSTIC, diagnostic)):
        atomic_write_json(protocol / name, {"tokens": list(tokens)})


def _input(tokens, prefix, offset, case, slot, ordinal):
    start = offset + slot
    prompt = prefix + tokens[start:start + case.input_tokens - len(prefix)]
    return Input(ordinal, case.group, case.kind, case.input_tokens, case.output_tokens,
                 case.prefix_tokens, prompt)


def _task_step(row, sample, selected, step):
    try:
        _, excess = mixed.prediction(step, allow_extra=True)
    except mixed.NonfinitePrediction:
        if selected:
            sample.append([step[0], "nonfinite"])
        else:
            row["probability_error"] = "nonfinite"
        return
    except (TypeError, ValueError):
        if selected:
            raise
        row.setdefault("probability_error", "invalid")
        return
    if selected:
        sample.append(deepcopy(step))
    elif excess:
        row.setdefault("probability_error", "invalid")


def _send(scope, row, request, top_k, selected, send, elapsed):
    native = "config" in scope
    sample = []
    emitted = 0

    def emit(token, top=None, extra=None):
        nonlocal emitted
        stamp = elapsed()
        if emitted == 0:
            row["first"] = stamp
        row["last"] = stamp
        emitted += 1
        if type(token) is not int or token < 0 or emitted > request.output_tokens:
            raise ValueError("Invalid S4 token")
        if native:
            if extra is not None:
                raise ValueError("Unexpected S4 supplemental probabilities")
            top = precision.projection(top, top_k, scope["binding_quality"])
            if selected:
                sample.append([token, top])
            elif isinstance(top, str) and row.get("probability_error") != "nonfinite":
                row["probability_error"] = top
        elif top_k:
            step = [token, top] if extra is None else [token, top, extra]
            _task_step(row, sample, selected, step)
        elif top is not None or extra is not None:
            raise ValueError("Unexpected S4 probability evidence")

    row["start"] = elapsed()
    facts = send(request, top_k, emit)
    row["end"] = elapsed()
    if (facts["binding"] != scope["binding"] or facts.keys() - {
        "binding", "request_id", "input_tokens", "top_k", "cached_tokens", "chunks",
        "kv_tokens", "overlap_steps", "box_request",
    }):
        raise ValueError("Unbound isolated S4 response")
    row.update({k: v for k, v in facts.items() if k != "binding"})
    row["output_tokens"] = emitted
    return sample


def _run(scope, selected, tokens, kind, prepare, send, samples, origin):
    config = scope["isolated_mixed"]
    state = isolated.Stream(config, kind)
    prefix, offset = isolated.inputs(tokens, config, kind)
    boundary = prepare(kind, prefix)
    if (boundary["binding"] != scope["binding"] or boundary["reset"] is not True
            or boundary["primed_tokens"] != len(prefix)):
        raise ValueError("Failed isolated S4 cache preparation")
    rows = []
    segment = {"kind": kind, "reset": True, "primed_tokens": len(prefix), "rows": rows}
    if prefix:
        segment["prime"] = {k: boundary[k] for k in ("request_id", "box_request") if k in boundary}
    top_k = scope["config"]["top_k"] if "config" in scope else scope["top_k"]
    c = config["concurrency"]
    lock = threading.Lock()
    failed = threading.Event()
    completion = 0

    def elapsed():
        return (time.monotonic_ns() - origin) / 1_000_000

    base = len(isolated.CASES) + isolated.KINDS.index(kind) * state.capacity

    def issue(lane, reserved):
        window, ordinal, slot = state.issue()
        row = {"lane": lane, "window": window, "ordinal": ordinal, "reserved": reserved}
        rows.append(row)
        return row, slot

    def worker(lane):
        nonlocal completion
        try:
            ready.wait()
            row, slot = initial[lane]
            while not failed.is_set():
                ordinal = row["ordinal"]
                case = isolated.CASES[ordinal - 1] if ordinal else state.cases[0]
                request = _input(tokens, prefix, offset, case, slot, ordinal or base + slot + 1)
                sample = _send(scope, row, request, top_k, ordinal in selected, send, elapsed)
                with lock:
                    row.update(completion=completion, released=elapsed())
                    completion += 1
                    if ordinal:
                        samples[ordinal] = {
                            "id": ordinal, "request_id": row["request_id"],
                            **({"sample": sample} if ordinal in selected else {}),
                        }
                    state.finish(lane, row["window"], row["end"] - row["start"])
                    if state.done:
                        return
                    row, slot = issue(lane, row["released"])
        except BaseException:
            failed.set()
            raise

    with ThreadPoolExecutor(max_workers=c) as pool:
        ready = threading.Barrier(c + 1, timeout=10)
        tasks = [pool.submit(worker, i) for i in range(c)]
        start = elapsed()
        initial = [issue(i, start) for i in range(c)]
        ready.wait()
        for task in tasks:
            task.result()
    return segment


def measure(scope, result, send, prepare):
    if prepare is None:
        raise ValueError("Isolated mixed requires prepare(kind, prefix_tokens)")
    native = "config" in scope
    if native:
        chosen = (sorted(map(int, scope["reference"])) if scope["reference"] is not None
                  else matrix.select(isolated.CASES))
    else:
        chosen = scope["selected"]
    config = scope["isolated_mixed"]
    tokens = isolated.corpus(Path(scope.get("inputs", ".")), isolated.FORMAL, config)
    samples = {}
    origin = time.monotonic_ns()
    streams = [_run(scope, chosen, tokens, kind, prepare, send, samples, origin)
               for kind in isolated.KINDS]
    ledger = {"binding": scope["binding"], "repetition": scope["repetition"], "streams": streams}
    if native:
        ledger.update({k: scope[k] for k in ("config", "protocol", "anchor")})
        ledger.update(selected=chosen, rows=[samples[r.ordinal] for r in isolated.CASES])
    else:
        ledger["requests"] = [
            {"ordinal": case.ordinal, "kind": case.kind, "input_tokens": case.input_tokens,
             "output_tokens": case.output_tokens, "top_k": scope["top_k"],
             **{k: v for k, v in samples[case.ordinal].items() if k != "id"}}
            for case in isolated.CASES
        ]
    document = isolated.result(scope, ledger, set())
    if not native:
        ledger["scenarios"] = document["scenarios"]
    atomic_write_json(Path(scope["ledger"]), ledger)
    atomic_write_json(Path(result), document)


def diagnostic_load(prepare, send):
    """Run only diagnostic inputs. Finish and drain each class before switching."""
    context = json.loads(os.environ["INFERRSI_S4_DIAGNOSTIC"])
    config, kinds = context["load"], context["kinds"]
    window = json.loads(os.environ.get("INFERRSI_PROFILE_WINDOW", "{}"))
    sizes = diagnostic.counts(config, kinds, window)
    seconds = window["count"] / len(kinds) if window.get("kind") == "seconds" else 0
    tokens = isolated.corpus(Path(context["protocol"]), isolated.DIAGNOSTIC, config)
    receipts = []
    for kind, size in sizes.items():
        prefix, offset = isolated.inputs(tokens, config, kind)
        case = isolated.BY_KIND[kind][0]
        sent = slot = 0
        with ThreadPoolExecutor(max_workers=config["concurrency"]) as pool:
            while True:
                if not slot or slot + size > isolated.capacity(config):
                    boundary = prepare(kind, prefix)
                    if boundary["reset"] is not True or boundary["primed_tokens"] != len(prefix):
                        raise ValueError("Invalid diagnostic cache boundary")
                    slot = 0
                if not sent:
                    deadline = time.monotonic() + seconds
                requests = (_input(tokens, prefix, offset, case, slot + i, sent + i + 1)
                            for i in range(size))
                for _ in pool.map(send, requests):
                    pass
                sent += size
                slot += size
                if time.monotonic() >= deadline:
                    break
        receipts.append({"kind": kind, "requests": sent})
    return {"corpus": isolated.DIAGNOSTIC, "classes": receipts}
