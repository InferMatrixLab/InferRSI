"""Run the synchronous CPU adapter with explicit evidence for resumed requests."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace


def scenario(spec):
    size = spec["block_size"]
    requests = {
        key: dict(prompt=[ord(key)] * size, priority=index, arrival_time=1.0,
                  tokens=spec["requests"][key]["tokens"])
        for index, key in enumerate("AB")
    }
    return dict(id="pressure", trigger="resume", block_size=size, slots=2, capacity=2,
                budget=2 * size, seed=spec["seed"], policy=spec["policy"],
                max_steps=spec["max_steps"], requests=requests)


def variations(spec):
    """Vary boundary alignment and request overlap while fixing the scheduler's token tape."""
    size = spec["block_size"]
    rng = Random(spec["seed"])
    base = {key: spec[key] for key in ("block_size", "capacity", "seed", "policy", "max_steps")}

    def case(name, trigger, lengths, budget, *, shared=0, slots=None, **options):
        prefix = [rng.randrange(1, 64) for _ in range(shared)]
        requests = {}
        for index, length in enumerate(lengths):
            key = chr(ord("A") + index)
            requests[key] = dict(prompt=prefix + [ord(key)] * (length - shared),
                                 tokens=[rng.randrange(1, 128) for _ in range(index + 1)],
                                 priority=index, arrival_time=1.0)
        return base | dict(id=name, trigger=trigger, requests=requests, budget=budget,
                           slots=slots or len(requests), **options)

    boundary = (size - 1, size, size + 1)
    return [
        case("boundary_mixed", "mixed", boundary, 2 * size - 1),
        case("long_chunk", "chunk", (3 * size + 1,), size - 1),
        case("shared_readers", "shared_release", (2 * size + 1, 2 * size + 2, 2 * size + 3),
             2 * size, shared=2 * size),
        case("cancel_peer", "cancel", boundary, 3 * size, cancel="B"),
        case("prefix_divergence", "prefix_hit", (2 * size + 1,) * 2, 2 * size + 1,
             shared=2 * size - 1, slots=1),
    ]


def physical(pool):
    queue = pool.free_block_queue
    node = queue.fake_free_list_head
    free_ids = []
    linked = node.prev_free_block is None and queue.fake_free_list_tail.next_free_block is None
    for _ in range(len(pool.blocks) + 1):
        previous, node = node, node.next_free_block
        if node is None:
            break
        linked &= node.prev_free_block is previous
        if node is queue.fake_free_list_tail:
            break
        free_ids.append(node.block_id)
        linked &= 0 <= node.block_id < len(pool.blocks) and pool.blocks[node.block_id] is node
    cached_ids = [
        block.block_id
        for entry in pool.cached_block_hash_to_block._cache.values()
        for block in (entry.values() if isinstance(entry, dict) else (entry,))
    ]
    return dict(free_ids=free_ids, linked=linked and node is queue.fake_free_list_tail,
                cached_ids=sorted(cached_ids))


class Boundary:
    """Record token delivery in request order, independently of inter-request batching."""

    def __init__(self, engine):
        if engine.connector is not None:
            raise ValueError("Unexpected scheduler connector")
        self.engine = engine
        self.output = engine.structured_output_manager
        self.reset = engine.reset_connector_cache
        self.local_reset = "reset_connector_cache" in vars(engine)
        self.tokens = {}
        self.calls = []
        self.grammar_calls = []
        self.connector = None

        class Output:
            __slots__ = ()

            def __getattr__(_, name):
                return getattr(self.output, name)

            def accept_tokens(_, request, new_token_ids):
                key = request.request_id
                if engine.requests.get(key) is not request or not new_token_ids:
                    raise ValueError("Unverified token delivery")
                self.tokens.setdefault(key, []).extend(new_token_ids)
                return self.output.accept_tokens(request, new_token_ids)

            def grammar_bitmask(
                _, requests, structured_output_request_ids, scheduled_spec_decode_tokens,
            ):
                self.grammar_calls.append(list(structured_output_request_ids))
                return None

        def traced_reset():
            if engine.connector is not self.connector:
                raise ValueError("Unexpected scheduler connector")
            self.calls.append("reset_connector_cache")
            return self.reset()

        self.proxy = engine.structured_output_manager = Output()
        self.traced_reset = engine.reset_connector_cache = traced_reset

    def _verify(self):
        if (self.engine.connector is not self.connector
                or self.engine.structured_output_manager is not self.proxy
                or self.engine.reset_connector_cache is not self.traced_reset):
            raise ValueError("Unverified scheduler boundary")

    def progress(self):
        """Snapshot interactions at the same scheduler boundary as the ledger observation."""
        self._verify()
        return dict(accepted={key: list(tokens) for key, tokens in self.tokens.items()},
                    running_resets=list(self.calls), grammar_calls=list(self.grammar_calls))

    def restore(self):
        engine = self.engine
        engine.connector = None
        engine.structured_output_manager = self.output
        if self.local_reset:
            engine.reset_connector_cache = self.reset
        else:
            vars(engine).pop("reset_connector_cache", None)

    def observe(self):
        """Probe an empty grammar batch and all connector responses after drain."""
        engine = self.engine
        running = self.calls
        resets = []

        def connector(reply, calls):
            def reset_cache():
                calls.append("reset_cache")
                return reply

            return SimpleNamespace(reset_cache=reset_cache) if reply is not None else None

        try:
            self._verify()
            grammar = engine.get_grammar_bitmask(SimpleNamespace(
                has_structured_output_requests=True, num_scheduled_tokens={},
                scheduled_spec_decode_tokens={},
            ))
            self._verify()
            for acknowledgement in (False, True, None):
                for requested in (False, True):
                    self.calls = []
                    self.connector = engine.connector = connector(acknowledgement, self.calls)
                    result = engine.reset_prefix_cache(reset_connector=requested)
                    self._verify()
                    resets.append([requested, acknowledgement, self.calls, result])
        finally:
            self.restore()
        return dict(accepted=self.tokens, running_resets=running, resets=resets,
                    grammar_calls=self.grammar_calls, grammar_empty=grammar is None)


def monitor(targets):
    """Record first execution of each selected source line in the isolated interpreter."""
    seen = {path: set() for path in targets}
    paths = {"/source/" + path: path for path in targets}
    lines = {path: set(numbers) for path, numbers in targets.items()}
    monitoring = sys.monitoring
    tool = monitoring.COVERAGE_ID

    def record(code, line):
        path = paths.get(code.co_filename)
        if path is not None and line in lines[path]:
            seen[path].add(line)
        return monitoring.DISABLE

    if targets:
        monitoring.use_tool_id(tool, "host replay")
        monitoring.register_callback(tool, monitoring.events.LINE, record)
        monitoring.set_events(tool, monitoring.events.LINE)
    return seen


def run():
    sys.path.insert(0, "/model")
    import adapter

    paths = []
    for relative in json.loads(Path("/model/host-modules.json").read_bytes()):
        module = sys.modules[relative.removesuffix(".py").replace("/", ".")]
        paths.append(Path(module.__file__).resolve().relative_to("/source").as_posix())
    torch = adapter.torch
    adapter.send(stage="loaded", files=paths, torch=torch.__version__,
                 python=sys.implementation.cache_tag,
                 cpu=torch.version.cuda is None and torch.version.hip is None)
    work_rows, state = adapter.work_rows, adapter.state

    def rows(plan):
        cached = plan.scheduled_cached_reqs
        if not cached.resumed_req_ids:
            return work_rows(plan)
        ordinary = replace(cached, resumed_req_ids=set())
        result = work_rows(replace(plan, scheduled_cached_reqs=ordinary))
        for key in cached.resumed_req_ids:
            if key in result and key in cached.all_token_ids:
                result[key]["resume"] = cached.all_token_ids[key]
        return result

    def request_state(request):
        if request.status == adapter.RequestStatus.PREEMPTED:
            return "preempted"
        return state(request)

    def observe(snapshot):
        def capture(engine):
            return snapshot(engine) | physical(engine.kv_cache_manager.block_pool)
        return capture

    scheduler, send = adapter.scheduler, adapter.send
    boundary = None
    seen = monitor(json.loads(Path("/model/changed-lines.json").read_bytes()))

    def create(case):
        nonlocal boundary
        engine = scheduler(case)
        boundary = Boundary(engine)
        return engine

    def report(**event):
        nonlocal boundary
        if event["stage"] == "drained":
            event["boundary"] = boundary.observe()
            boundary = None
            event["reached"] = {path: sorted(lines) for path, lines in seen.items()}
        else:
            event["boundary"] = boundary.progress()
        send(**event)

    adapter.scheduler, adapter.send = create, report
    adapter.work_rows, adapter.state = rows, request_state
    adapter.inventory = observe(adapter.inventory)
    adapter.snapshot = observe(adapter.snapshot)
    for line in sys.stdin:
        try:
            if not adapter.exercise(json.loads(line)):
                break
        finally:
            if boundary is not None:
                boundary.restore()


if __name__ == "__main__":
    run()
