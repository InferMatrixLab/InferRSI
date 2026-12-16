"""Queue immutable public candidates and collect their task-owned assessments."""

import math
import time
from collections import deque

from ..executor.gpu_queue import GPUQueue
from ..records.artifact_primitives import sha256
from ..records.atomic_json import atomic_write_json


def screen_candidates(root, variants, evaluate, *, capacity=2, reverse=False):
    """Run every submitted variant, optionally revisiting in reverse order.

    The caller supplies the frozen public evaluator. One queue owns the device
    group. Preparation of the next snapshot can overlap the active trial.
    Return all attempts in admission order. No final or promotion occurs here.
    """
    if not variants or len({v.name for v in variants}) != len(variants):
        raise ValueError("expected distinct variant names")
    if len({v.base_sha256 for v in variants}) != 1:
        raise ValueError("mixed candidate bases")
    pending = deque()
    attempts = []

    def run(directory, variant):
        start = time.monotonic()
        source = directory / "candidate.py"
        if sha256(source) != variant.sha256:
            raise ValueError("candidate changed before execution")
        assessment = evaluate(directory)
        if sha256(source) != variant.sha256:
            raise ValueError("candidate changed during execution")
        if assessment["status"] == "completed":
            value = assessment["score"]
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError("invalid public score")
        atomic_write_json(directory / "assessment.json", assessment)
        return dict(
            name=variant.name,
            sha256=variant.sha256,
            attempt=directory.name,
            seconds=time.monotonic() - start,
            status=assessment["status"],
            reason=assessment.get("reason"),
            score=assessment.get("score"),
            reused="measurement/reuse-origin.json" in assessment.get("evidence_files", {}),
        )

    def collect():
        attempt = pending.popleft().result()
        attempts.append(attempt)
        atomic_write_json(root / "attempts.json", attempts)
        if attempt["status"] not in ("completed", "candidate_failure"):
            raise RuntimeError("incomplete public evaluation, inspect the retained attempt")
        if reverse and attempt["reused"]:
            raise ValueError("reverse visits require fresh measurements")

    visits = list(variants) + (list(reversed(variants)) if reverse else [])
    with GPUQueue(capacity=capacity) as queue:
        for i, variant in enumerate(visits, 1):
            if len(pending) == capacity:
                collect()
            directory = root / f"attempt-{i:04d}"
            directory.mkdir(mode=0o700)
            (directory / "candidate.py").write_bytes(variant.source)
            pending.append(queue.submit(run, directory, variant))
        while pending:
            collect()
    return attempts


def iterate(steps, propose, evaluate, *, overlap=False):
    """Schedule paired lookahead without concurrent writes to a session.

    Each proposal sees settled earlier results. With overlap, the producer
    starts the second edit of each pair before collecting the first result.
    The last proposal is always drained. All exceptions propagate.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("expected a positive step count")
    history = []
    if not overlap:
        for step in range(1, steps + 1):
            history.append(evaluate(step, propose(step, tuple(history))))
        return history

    with GPUQueue(capacity=1) as jobs:
        for first in range(1, steps + 1, 2):
            settled = tuple(history)
            pending = jobs.submit(evaluate, first, propose(first, settled))
            if first < steps:
                following = propose(first + 1, settled)
            history.append(pending.result())
            if first < steps:
                history.append(evaluate(first + 1, following))
    return history
