"""Run the synchronous CPU adapter with explicit evidence for resumed requests."""

import json
import sys
from dataclasses import replace
from pathlib import Path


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

    adapter.work_rows, adapter.state = rows, request_state
    adapter.inventory = observe(adapter.inventory)
    adapter.snapshot = observe(adapter.snapshot)
    for line in sys.stdin:
        if not adapter.exercise(json.loads(line)):
            break


if __name__ == "__main__":
    run()
