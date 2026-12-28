"""Approximate the frozen S4 text matrix without consulting candidate measurements."""

from collections import Counter, defaultdict
from math import log
from statistics import geometric_mean, mean

from ....evaluator._s4_matrix import matrix
from .contracts import StepSpec


def cost_features(parent, candidate):
    """Use dimensionless contrasts so observations can transfer across batch sizes."""
    return tuple(log(b / a) for a, b in zip(parent, candidate, strict=True))


def step_costs(deployment, rows, latency):
    """Expose service, blocking, per-sequence work, graph coverage and padding."""
    hits = padding = 0.0
    for row in rows:
        if row["cuda_graph_hit"]:
            size = len(row["lengths"])
            hits += 1
            padding += min(n for n in deployment.cudagraph_capture_sizes if n >= size) / size - 1
    service = sum(r["ms"] for r in rows)
    blocking = sum(r["ms"] ** 2 for r in rows) / service
    return latency, service, blocking, 1.0, 1 + hits / len(rows), 1 + padding / len(rows)


def matrix_steps(config):
    """Count per-request step exposures as the closed-loop decode pool fills and drains."""
    if config.get("profile") not in ("short", "mixed", "long"):
        return {}
    requests = matrix(config["profile"])
    concurrency = config.get("concurrency", len(requests))
    if type(concurrency) is not int or concurrency <= 0:
        raise ValueError("Invalid S4 concurrency")
    counts = Counter(r.kind for r in requests)
    workload = defaultdict(Counter)
    # Between completions the active set is constant. Use the midpoint context for that span.
    pending = iter(requests)
    active = {}
    while True:
        while len(active) < concurrency and (request := next(pending, None)):
            active[request] = request.output_tokens - 1
            prefix = request.prefix_tokens if request.kind == "P" else 0
            workload[request.kind][StepSpec("prefill", (request.input_tokens,), prefix)] = 1
        if not active:
            break
        span = min(active.values())
        step = StepSpec(
            "decode",
            tuple(
                r.input_tokens + r.output_tokens - 1 - left + span // 2
                for r, left in active.items()
            ),
        )
        for r in active:
            workload[r.kind][step] += span / counts[r.kind]
        active = {r: left - span for r, left in active.items() if left > span}
    return dict(workload)


def matrix_latency(workload, costs):
    """Match S4's equal weighting of bucket means, retaining per-step units for edit costs."""
    return geometric_mean(
        sum(costs[step] * count for step, count in group.items()) / sum(group.values())
        for group in workload.values()
    )


def scheduler_latency(config, window, timeline, decode_ms):
    """Reconstruct prompt queue times only for a complete, identifiable S4 prefill tiling."""
    requests = matrix(config["profile"])
    lengths = Counter()
    busy = Counter()
    finishes = {}
    for end, elapsed, batch in timeline:
        for index in batch:
            tile = window["requests"][index]
            prompt = tile.get("prompt")
            if type(prompt) is not int:
                return None
            lengths[prompt] += tile["length"]
            if finishes.get(prompt) != end:
                busy[prompt] += elapsed
            finishes[prompt] = end
    expected = {
        r.ordinal: r.input_tokens - (r.prefix_tokens if r.kind == "P" else 0) for r in requests
    }
    if lengths != expected:
        return None

    # Approximate admission by the preceding completion that freed a prefill slot.
    concurrency = config.get("concurrency", len(requests))
    ordered = sorted(finishes.values())
    groups = defaultdict(list)
    for i, r in enumerate(requests):
        admitted = ordered[i - concurrency] if i >= concurrency else 0.0
        queued = max(busy[r.ordinal], finishes[r.ordinal] - admitted)
        groups[r.kind].append(queued + decode_ms[r.kind])
    return geometric_mean(mean(values) for values in groups.values())
