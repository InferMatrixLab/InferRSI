"""Synchronous continuous batching over a single frozen S4 text matrix."""

from bisect import bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from heapq import heappop, heappush
from statistics import mean, median
from time import monotonic
from typing import Protocol

from ....evaluator import s4
from ....evaluator._s4_matrix import Request, check_execution, geomean_rate, matrix
from ._sched_sandbox import STEP_BUDGET, DriverError
from .contracts import CalibrationProfile, SchedulerSpec, StepCost, StepSpec, is_positive_finite


@dataclass
class DesResult:
    """Spans index cumulative costs at dispatch trigger, first token and final token.

    A reset preceding step i references an earlier completion count (zero for
    external time) and the coefficients of request start and tail latency.
    """

    buckets: dict[str, dict[str, float]]
    rows: list[dict]
    rate: float
    stats: dict
    plan: list[list[list[int]]]
    costs: list[StepCost]
    spans: dict[int, tuple[int, int, int]]
    open_loop: bool = False
    clock_resets: dict[int, tuple[int, int, int]] = field(default_factory=dict)


class ServingDesBackend(Protocol):
    """Contract shared by the online simulator and offline comparison backends."""

    def __call__(
        self,
        config: dict,
        scheduler: SchedulerSpec,
        price: Callable[[StepSpec], StepCost],
        *,
        block_size: int,
        capacity_blocks: int | None,
        calibration: CalibrationProfile,
        deadline: float | None = None,
        decide_step: Callable | None = None,
        native_steps: list[dict] | None = None,
        host_delta_ms: float = 0.0,
    ) -> DesResult: ...


def aggregate_buckets(samples, aggregate):
    """Reduce repeated bucket measurements before computing the geometric mean rate."""
    reduce = {"mean": mean, "median": median}[aggregate]
    if not samples or any(s.keys() != samples[0].keys() for s in samples):
        raise ValueError("Incomplete S4 bucket repetitions")
    return {
        kind: {key: reduce(s[kind][key] for s in samples) for key in ("ttft", "tpot", "e2e")}
        for kind in samples[0]
    }


def compare_trajectory(profile, rows, observed_rows=None):
    """Separate mandatory execution coverage from exact agreement with measured counters."""
    requests = matrix(profile)
    expected = {r.ordinal for r in requests}
    predicted = {row["id"]: row for row in rows}
    observed = {row["id"]: row for row in observed_rows or ()}
    if (
        len(predicted) != len(rows)
        or predicted.keys() != expected
        or (
            observed_rows is not None
            and (len(observed) != len(observed_rows) or observed.keys() != expected)
        )
    ):
        raise ValueError("Incomplete or duplicate S4 request IDs")
    violations = []
    compared = dict.fromkeys(("cached_tokens", "chunks", "overlap_steps", "kv_tokens"), 0)
    matches = compared.copy()
    for r in requests:
        row = predicted[r.ordinal]
        try:
            check_execution(r, row, row["top_k"])
        except (ValueError, KeyError):
            violations.append(r.ordinal)
        actual = observed.get(r.ordinal, {})
        for key in compared:
            if key in actual:
                compared[key] += 1
                matches[key] += row.get(key) == actual[key]
    return dict(valid=not violations, violations=violations, compared=compared, matches=matches)


@dataclass(slots=True, eq=False)
class _Sequence:
    req: Request
    start: float
    start_idx: int
    ready: float
    first: float = 0.0
    first_idx: int = 0
    emitted: int = 0
    computed: int = 0
    blocks: int = 0
    shared: int = 0
    cached: int = 0
    chunks: int = 0
    overlap: int = 0


class _BlockPool:
    """Count each full M/P prefix once and evict only unreferenced prefixes in LRU order."""

    def __init__(self, size, capacity):
        self.size = size
        self.capacity = capacity
        self.used = self.peak = self.evictions = 0
        self.prefixes = {}
        self.refs = Counter()
        self.unused = {}

    def shared_blocks(self, seq):
        if seq.blocks or not seq.req.prefix_tokens:
            return 0
        return self.prefixes.get(seq.req.group, 0)

    def can_admit(self, seq, shared):
        """vLLM checks the full input at admission but allocates only the scheduled chunk."""
        if self.capacity is None:
            return True
        available = self.capacity - self.used + sum(self.prefixes[g] for g in self.unused)
        if seq.req.group not in self.unused:
            available += shared
        return seq.req.input_tokens + seq.emitted <= available * self.size

    def grow(self, seq, tokens, shared):
        blocks = (tokens + self.size - 1) // self.size
        if blocks == seq.blocks:
            return True
        extra = blocks - seq.blocks - shared
        group = seq.req.group
        if self.capacity is not None:
            while self.used + extra > self.capacity:
                victim = next((g for g in self.unused if not shared or g != group), None)
                if victim is None:
                    return False
                del self.unused[victim]
                self.used -= self.prefixes.pop(victim)
                self.evictions += 1
        if shared:
            self.unused.pop(group, None)
            self.refs[group] += 1
            seq.shared = shared
        self.used += extra
        self.peak = max(self.peak, self.used)
        seq.blocks = blocks
        return True

    def publish(self, seq):
        count = seq.req.prefix_tokens // self.size
        if count and not seq.shared:
            self.prefixes[seq.req.group] = seq.shared = count
            self.refs[seq.req.group] += 1

    def release(self, seq):
        self.used -= seq.blocks - seq.shared
        if seq.shared:
            group = seq.req.group
            self.refs[group] -= 1
            if not self.refs[group]:
                self.unused[group] = None
        seq.blocks = seq.shared = seq.computed = 0


def _decision(callback, step, scheduler, running, waiting, pool, native_steps):
    """Expose only admitted work. Resolve untrusted request IDs against this step's queues."""

    def view(seq):
        cached = pool.shared_blocks(seq) * pool.size
        return dict(
            id=seq.req.ordinal,
            input_tokens=seq.req.input_tokens,
            output_tokens=seq.req.output_tokens,
            emitted=seq.emitted,
            computed=seq.computed,
            remaining=seq.req.input_tokens + seq.emitted - seq.computed - cached,
        )

    budget = scheduler.max_num_batched_tokens
    limit = scheduler.max_seq_prefill_tokens
    native = native_steps is not None
    if native:
        # V1 owns its queues. Only newly admitted requests cross the process boundary.
        choice = callback({"waiting": [view(s) for s in waiting if not s.chunks]})
    else:
        choice = callback(
            dict(
                step=step,
                max_num_seqs=scheduler.max_num_seqs,
                max_num_batched_tokens=budget,
                max_seq_prefill_tokens=limit,
                running=[view(s) for s in running],
                waiting=[view(s) for s in waiting],
            )
        )
    if isinstance(choice, list):
        if native or len(choice) != 2:
            raise DriverError
        tokens, cap = choice
        if (
            type(tokens) is not int
            or type(cap) is not int
            or not (0 < tokens <= budget and 0 < cap <= (limit or budget))
        ):
            raise DriverError
        return tokens, cap, None, []

    fields = {"batch", "preempted"}
    if native:
        fields.update(("computed", "occupied", "schedule_ns"))
    if not isinstance(choice, dict) or choice.keys() - fields:
        raise DriverError
    batch = choice.get("batch")
    victims = choice.get("preempted", [])
    if not isinstance(batch, list) or not batch or not isinstance(victims, list):
        raise DriverError
    if native:
        prior = choice.get("computed")
        occupied = choice.get("occupied")
        duration = choice.get("schedule_ns")
        if (
            not isinstance(prior, list)
            or len(prior) != len(batch)
            or type(occupied) is not int
            or pool.capacity is None
            or not 0 <= occupied <= pool.capacity
            or type(duration) is not int
            or not 0 <= duration <= STEP_BUDGET * 1e9
        ):
            raise DriverError
        pool.peak = max(pool.peak, occupied)
        native_steps.append(choice)
    available = {s.req.ordinal: s for s in (*running, *waiting)}
    evict = []
    for key in victims:
        if type(key) is not int or available.get(key) not in running:
            raise DriverError
        evict.append(available.pop(key))
    selected = []
    slots = scheduler.max_num_seqs - len(running) + len(evict)
    left = budget
    for i, item in enumerate(batch):
        if not isinstance(item, list) or len(item) != 2 or any(type(n) is not int for n in item):
            raise DriverError
        key, count = item
        seq = available.pop(key, None)
        if seq is None:
            raise DriverError
        new = seq in waiting
        slots -= new
        if native:
            # V1 can recover full blocks from any preempted request, including decode.
            computed = prior[i]
            if (
                type(computed) is not int
                or computed < seq.computed
                or (
                    computed != seq.computed
                    and (
                        not new
                        or not scheduler.enable_prefix_caching
                        or computed % pool.size
                        or (not seq.chunks and computed > seq.req.prefix_tokens)
                    )
                )
            ):
                raise DriverError
        else:
            computed = seq.computed + pool.shared_blocks(seq) * pool.size
        remaining = seq.req.input_tokens + seq.emitted - computed
        maximum = min(limit, remaining) if limit else remaining
        if (
            slots < 0
            or not 0 < count <= min(maximum, left)
            or (new and not scheduler.enable_chunked_prefill and count != maximum)
        ):
            raise DriverError
        left -= count
        selected.append((seq, count, computed))
    return budget, limit, selected, evict


def simulate(
    config,
    scheduler,
    price,
    *,
    block_size,
    capacity_blocks,
    calibration,
    deadline=None,
    decide_step=None,
    native_steps=None,
    host_delta_ms=0.0,
) -> DesResult:
    """Advance a virtual clock at admissions and synchronous engine completion boundaries."""
    if config["profile"] not in ("short", "mixed", "long"):
        raise ValueError("unsupported_profile")
    if scheduler.async_scheduling:
        raise ValueError("async_scheduling")
    requests = matrix(config["profile"])
    concurrency = config.get("concurrency", len(requests))
    open_loop = config.get("interval_ms", 0) > 0
    if (
        type(concurrency) is not int
        or not 2 <= concurrency <= len(requests)
        or (open_loop and concurrency < len(requests))
    ):
        raise ValueError("Invalid S4 concurrency")
    longest = max(r.input_tokens + r.output_tokens - 1 for r in requests)
    if (
        type(block_size) is not int
        or block_size <= 0
        or (
            capacity_blocks is not None
            and (type(capacity_blocks) is not int or longest > capacity_blocks * block_size)
        )
    ):
        raise ValueError("insufficient_kv_capacity")
    pool = _BlockPool(block_size, capacity_blocks)
    native = native_steps is not None
    tokens = scheduler.max_num_batched_tokens
    head, tail = calibration.alpha_req_start_ms, calibration.alpha_req_tail_ms
    running, waiting, arrivals = [], deque(), []
    rows, costs, plan, spans, completions = [], [], [], {}, []
    producers, blocked, resets = {}, {}, {}
    pending = iter(requests)

    def dispatch(start):
        r = next(pending, None)
        if r is None:
            return
        seq = _Sequence(r, start, len(costs), start + head)
        # P is dispatched on time but cannot submit its shared prefix until M emits.
        if r.kind == "P":
            if r.group not in producers:
                blocked[r.group] = seq
                return
            seq.ready = max(start, producers[r.group].first) + head
        heappush(arrivals, (seq.ready, r.ordinal, seq))

    for index in range(concurrency):
        dispatch(s4.arrival(config, index) if open_loop else 0.0)

    now = idle = wait = mixed_ms = 0.0
    peak_waiting = peak_running = preemptions = mixed = total = graph_tokens = 0
    while len(rows) < len(requests):
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError
        if not running and not waiting and arrivals:
            ready, _, leader = arrivals[0]
            if not costs or ready > now:
                # A wait transfers the clock dependency to the arrival that ended it.
                source = leader.start_idx
                reset = (source, 1, int(source != 0))
                if leader.req.kind == "P":
                    producer = producers[leader.req.group]
                    if producer.first > leader.start:
                        reset = (producer.first_idx, 1, 0)
                resets[len(costs)] = reset
                if costs:
                    idle += ready - now
                now = ready
        while arrivals and arrivals[0][0] <= now:
            waiting.append(heappop(arrivals)[2])
        budget, limit = tokens, scheduler.max_seq_prefill_tokens
        selection = None
        if decide_step is not None:
            budget, limit, selection, victims = _decision(
                decide_step, len(costs), scheduler, running, waiting, pool, native_steps
            )
            for victim in victims:
                running.remove(victim)
                pool.release(victim)
                waiting.appendleft(victim)
                preemptions += 1
        allowance = budget
        batch, chunks, prefixes, decode, scheduled = [], [], [], [], []
        evicted = False
        while budget:
            idx = len(batch)
            if selection is not None:
                if idx == len(selection):
                    break
                seq, count, prior = selection[idx]
                new = seq in waiting
                shared = (prior - seq.computed) // block_size
            else:
                # FCFS schedules a prefix of the running queue, preempting from its tail.
                new = idx == len(running)
                if new and (evicted or not waiting or idx == scheduler.max_num_seqs):
                    break
                seq = waiting[0] if new else running[idx]
                shared = pool.shared_blocks(seq) if new else 0
                prior = seq.computed + shared * block_size
            req = seq.req
            remaining = req.input_tokens + seq.emitted - prior
            if selection is None:
                count = min(limit, remaining) if limit else remaining
            if new and not scheduler.enable_chunked_prefill and count > budget:
                break
            if new and not native and not pool.can_admit(seq, shared):
                break
            count = min(count, budget)
            while not native and not pool.grow(seq, prior + count, shared):
                if selection is not None:
                    raise DriverError
                if new:
                    break
                victim = running.pop()
                pool.release(victim)
                waiting.appendleft(victim)
                preemptions += 1
                evicted = True
                if victim is seq:
                    break
            else:
                if new:
                    waiting.remove(seq)
                    running.append(seq)
                    if not seq.chunks:
                        wait += now - seq.ready
                        seq.cached = prior
                if seq.emitted and remaining == 1:
                    decode.append(prior)
                else:
                    chunks.append(count)
                    prefixes.append(prior)
                seq.computed = prior + count
                seq.chunks += seq.computed <= req.input_tokens
                budget -= count
                scheduled.append(seq)
                batch.append([req.ordinal, count])
                continue
            break
        if selection is not None and len(batch) != len(selection):
            raise DriverError
        if not batch:
            raise ValueError("unschedulable_request")
        peak_running = max(peak_running, len(running))
        peak_waiting = max(peak_waiting, len(waiting))
        if chunks:
            step = StepSpec(
                "mix" if decode else "prefill",
                lengths=() if decode else tuple(p + n for p, n in zip(prefixes, chunks)),
                prefill_tokens=tuple(chunks),
                prefill_prefixes=tuple(prefixes),
                decode_contexts=tuple(decode),
            )
        else:
            step = StepSpec("decode", tuple(decode))
        cost = price(step)
        elapsed = cost.duration(calibration) + calibration.step_host_ms + host_delta_ms
        if not is_positive_finite(elapsed):
            raise ValueError("Invalid DES step duration")
        now += elapsed
        if open_loop:
            completions.append(now)
        costs.append(cost)
        plan.append(batch)
        total += allowance - budget
        if cost.cuda_graph_hit:
            graph_tokens += len(decode)
        if chunks and decode:
            mixed += 1
            mixed_ms += elapsed
        concurrent = (
            sum(s.emitted > 0 and s.computed == s.req.input_tokens + s.emitted for s in scheduled)
            >= 2
        )
        for seq in scheduled:
            r = seq.req
            if seq.computed != r.input_tokens + seq.emitted:
                continue
            if not seq.emitted:
                seq.first, seq.first_idx = now, len(costs)
                if r.kind == "M":
                    if scheduler.enable_prefix_caching and not native:
                        pool.publish(seq)
                    producers[r.group] = seq
                    consumer = blocked.pop(r.group, None)
                    if consumer:
                        consumer.ready = max(consumer.start, now) + head
                        heappush(arrivals, (consumer.ready, consumer.req.ordinal, consumer))
            elif concurrent:
                seq.overlap += 1
            seq.emitted += 1
            if seq.emitted == r.output_tokens:
                # Open-loop arrivals are scheduled up front, independently of engine time.
                start = bisect_right(completions, seq.start) if open_loop else seq.start_idx
                spans[r.ordinal] = (start, seq.first_idx, len(costs))
                rows.append(
                    dict(
                        id=r.ordinal,
                        input_tokens=r.input_tokens,
                        output_tokens=seq.emitted,
                        start=seq.start,
                        first=seq.first,
                        last=now,
                        end=now + tail,
                        cached_tokens=seq.cached,
                        chunks=seq.chunks,
                        kv_tokens=seq.computed,
                        overlap_steps=seq.overlap,
                        top_k=config.get("top_k", 0),
                    )
                )
                running.remove(seq)
                pool.release(seq)
                if not open_loop:
                    dispatch(now + tail)

    rows.sort(key=lambda r: r["id"])
    groups = defaultdict(list)
    for r, row in zip(requests, rows, strict=True):
        groups[r.kind].append(s4._metrics(row))
    buckets = {
        kind: {key: mean(m[key] for m in group) for key in group[0]}
        for kind, group in groups.items()
    }
    rate = geomean_rate({k: v["e2e"] for k, v in buckets.items()})
    stats = dict(
        steps=len(costs),
        peak_running=peak_running,
        peak_waiting=peak_waiting,
        idle_ms=idle,
        preemptions=preemptions,
        kv_peak_util=pool.peak / capacity_blocks if capacity_blocks else None,
        prefix_evictions=None if native else pool.evictions,
        chunks_per_prompt=mean(r["chunks"] for r in rows),
        avg_queue_wait_ratio=wait / sum(r["end"] - r["start"] for r in rows),
        effective_budget_util=total / (tokens * len(costs)),
        mix_step_ratio=mixed / len(costs),
        hol_blocking_ratio=mixed_ms / now,
        cg_hit_rate=sum(c.cuda_graph_hit for c in costs) / len(costs),
        cg_pad_ratio=sum(c.padded_tokens for c in costs) / max(1, graph_tokens),
    )
    if native:
        samples = [step["schedule_ns"] / 1e6 for step in native_steps]
        center = median(samples)
        stats.update(schedule_ms=center, schedule_mad_ms=median(abs(x - center) for x in samples))
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError
    return DesResult(buckets, rows, rate, stats, plan, costs, spans, open_loop, resets)
