"""Trusted service protocol adapter for the request-indexed S4 matrix."""

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue

from ...evaluator import _s4_isolated as isolated
from ...evaluator import _s4_matrix as matrix
from ...evaluator import _s4_precision as precision
from ...evaluator import _s4_review, s4
from ...records import service_io
from ...records.atomic_json import atomic_write_json
from . import _isolated

diagnostic_load = _isolated.diagnostic_load
prepare_inputs = _isolated.prepare_inputs


def configure(settings, policy):
    """Declare the multistage matrix without overriding the task's own quality gate."""
    if "s4" in settings["sampling"]:
        raise ValueError("S4 already configured")
    settings["sampling"]["s4"] = policy
    if "quality" not in settings and "quality" not in settings["commands"]:
        settings["quality"] = matrix.quality(policy["profile"])
        settings["commands"]["quality"] = matrix.QUALITY_COMMAND.copy()
    return settings


def configure_task(settings, profile):
    """Use a task client with private Top-5 request evidence and its own business checks."""
    sampling = settings["sampling"]
    if "s4" in sampling or "request_profile" in sampling or "mixed_review" in sampling:
        raise ValueError("Incompatible S4 request configuration")
    sampling.update(s4_mode="task", request_profile=profile)
    if "quality" not in settings and "quality" not in settings["commands"]:
        settings["quality"] = matrix.quality(profile)
        settings["commands"]["quality"] = matrix.QUALITY_COMMAND.copy()
    return settings


def configure_isolated(settings, *, concurrency=4, window_requests=None,
                       early_reject=False, profile_after_failures=3):
    """Opt a mixed matrix or request-profile client into the homogeneous protocol."""
    sampling = settings["sampling"]
    if "s4" in sampling:
        sampling["s4"]["concurrency"] = concurrency
    cfg = {"concurrency": concurrency, "profile_after_failures": profile_after_failures}
    if window_requests is not None:
        cfg["window_requests"] = window_requests
    sampling.update(adaptive=True, early_reject=early_reject, isolated_mixed=cfg)
    primary = next(obj for obj in settings["objectives"] if obj["id"] == settings["ranking"][0])
    limit = primary.get("bucket_regression_pct", 5)
    if not isinstance(limit, dict):
        primary["bucket_regression_pct"] = dict.fromkeys(isolated.KINDS, limit)
    isolated.options(settings)
    return settings


def evaluate(root, directory, settings, attempt, execution, stage, *, policy=None):
    """Run the same complete-wave stopping rule for both clients."""
    sampling = settings["sampling"]
    task = None
    if "request_profile" in sampling:
        task = _s4_review.TaskWindow(
            root, directory, sampling["request_profile"],
            execution.get("final_baseline") or attempt.get("initial"),
            load=isolated.options(settings),
        )
    documents, rates, request_ids = [], [], set()
    for i in range(sampling[attempt["role"]]["repetitions"]):
        name = f"measure-{i + 1:03d}"
        if "s4" in sampling:
            scope = s4.context(
                root, directory, settings, attempt, execution["binding"], documents,
                controlled=s4.controlled(attempt, execution),
                final_baseline=execution.get("final_baseline"),
                calibration=execution.get("s4_calibration", False),
            )
            Path(scope["ledger"]).parent.mkdir(parents=True, exist_ok=True)
            document = stage(name, s4_context=scope)
            summary = s4.verify(scope, document, request_ids)
            if summary["interrupted"]:
                return None, summary, None
        elif task:
            document = stage(name, s4_context=task.context(execution["binding"]))
            task.append(document)
        elif "isolated_mixed" in sampling:
            scope = isolated.task_context(root, directory, settings, attempt,
                                          execution["binding"], i + 1)
            document = stage(name, task_load=scope)
            isolated.verify_task(scope, document, request_ids)
        else:
            document = stage(name)
        documents.append(document)
        if s4.converged(settings, document, rates, policy):
            break
    return documents, None, task


def measure(result, send, *, prepare=None):
    """Call send(request, top_k, emit) once per input, then retain only selected output."""
    if "INFERRSI_S4_LOAD" in os.environ:
        scope = json.loads(os.environ["INFERRSI_S4_LOAD"])
        return _isolated.measure(scope, result, send, prepare)
    scope = service_io.read(Path(os.environ["INFERRSI_S4_CONTEXT"]))
    if "isolated_mixed" in scope:
        return _isolated.measure(scope, result, send, prepare)
    config = scope["config"]
    selected = (
        sorted(map(int, scope["reference"]))
        if scope["reference"] is not None
        else matrix.select(matrix.matrix(config["profile"]))
    )
    run = s4.Measurement(scope, selected)
    clock_lock = threading.Lock()
    events = SimpleQueue()
    stopped = threading.Event()
    unsent = iter(run.requests)
    count = len(run.requests)
    concurrency = config.get("concurrency", count)

    def elapsed():
        return (time.monotonic_ns() - origin) / 1_000_000

    def reduce_events():
        # Timestamp and enqueue atomically. Scoring must never hold the dispatch
        # lock, otherwise sampled requests change the offered load and TTFT.
        starts = {}
        try:
            while (event := events.get()) is not None:
                kind, value = event
                if kind == "start":
                    index, started = value
                    starts[index] = started
                elif kind == "token":
                    run.signal_point(*value, starts)
                else:
                    run.finish(value, starts)
                if scope["enforce"] and run.trigger and not stopped.is_set():
                    with clock_lock:
                        stopped.set()
                        run.stopped_ms = elapsed()
        except BaseException:
            stopped.set()
            raise

    def invoke():
        sample = []
        probability_error = None
        first = last = None
        emitted = 0

        def emit(token, top=None):
            nonlocal first, last, emitted, probability_error
            emitted += 1
            if emitted > request.output_tokens:
                raise ValueError("Excess S4 output")
            if type(token) is not int or token < 0:
                raise ValueError("Invalid S4 token")
            top = precision.projection(top, config["top_k"], scope["binding_quality"])
            if isinstance(top, str) and probability_error != "nonfinite":
                probability_error = top
            with clock_lock:
                last = elapsed()
                if first is None:
                    first = last
                if index in selected:
                    sample.append([token, top])
                    events.put(("token", (index, tuple(sample), last)))

        with clock_lock:
            # A submitted worker may start late or out of order. Reserve the next
            # ordinal only when dispatch is still allowed under the stop lock.
            if stopped.is_set():
                return
            request = next(unsent)
            index = request.ordinal
            start = elapsed()
            events.put(("start", (index, start)))
        facts = send(request, config["top_k"], emit)
        if not isinstance(facts, dict) or facts.get("binding") != scope["binding"]:
            raise ValueError("Mismatched S4 service binding")
        if not facts.keys() <= {
            "binding",
            "request_id",
            "input_tokens",
            "top_k",
            "cached_tokens",
            "chunks",
            "kv_tokens",
            "overlap_steps",
            "media",
            "media_tokens",
            "media_owner",
            "box_request",
        }:
            raise ValueError("Invalid S4 execution facts")
        with clock_lock:
            row = {
                **facts,
                "id": index,
                "start": start,
                "first": first,
                "last": last,
                "end": elapsed(),
                "output_tokens": emitted,
            }
            # The ledger retains one service binding after checking every response.
            del row["binding"]
            if index in selected:
                row["sample"] = sample
            elif probability_error:
                # Keep a request-level anomaly without revealing unselected predictions.
                row["probability_error"] = probability_error
            events.put(("terminal", row))

    # Bound outstanding submissions so an early decision can still avoid unsent work.
    slots = threading.Semaphore(concurrency)

    def release(task):
        if task.exception() is not None:
            stopped.set()
        slots.release()

    with ThreadPoolExecutor(max_workers=concurrency + 1) as pool:
        origin = time.monotonic_ns()
        reducer = pool.submit(reduce_events)
        tasks = []
        try:
            for request in run.requests:
                delay = s4.arrival(config, request.ordinal - 1) - elapsed()
                if stopped.wait(max(0, delay) / 1000):
                    break
                slots.acquire()
                if stopped.is_set():
                    break
                task = pool.submit(invoke)
                task.add_done_callback(release)
                tasks.append(task)
            for task in tasks:
                task.result()
        finally:
            events.put(None)
        reducer.result()
        if len(run.rows) == count:
            remaining = (run.duration - elapsed()) / 1000
            if remaining > 0:
                time.sleep(remaining)
    result = Path(result)
    rows = list(run.rows.values())
    atomic_write_json(
        Path(scope["ledger"]),
        {
            **{k: scope[k] for k in ("binding", "protocol", "repetition", "config", "anchor")},
            "rows": rows,
            "selected": selected,
            "signal": run.signal,
            "stopped_ms": run.stopped_ms,
        },
    )
    # A complete trace can still have insufficient coverage or probability mass.
    atomic_write_json(result, run.result())


def _quality(result):
    """Consume only the verified, completed measurements of this service activation."""
    context = service_io.read(Path(os.environ["INFERRSI_S4_CONTEXT"]))
    documents = [
        service_io.read(result.parent.parent / f"measure-{i + 1:03d}" / "result.json")
        for i in range(context["repetitions"])
    ]
    atomic_write_json(result, s4.quality_result(
        context, context["binding"], documents, review=context.get("review"),
    ))


if __name__ == "__main__":
    if not Path(sys.argv[1]).samefile(Path.cwd()):
        raise ValueError("S4 quality must run from the retained protocol")
    _quality(Path(sys.argv[2]))
