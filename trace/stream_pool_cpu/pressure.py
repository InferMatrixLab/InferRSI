"""Run the synchronous CPU adapter with explicit evidence for resumed requests."""

import json
import sys
from dataclasses import replace
from pathlib import Path

FILES = (
    "vllm/v1/core/block_pool.py",
    "vllm/v1/core/kv_cache_manager.py",
    "vllm/v1/core/kv_cache_utils.py",
    "vllm/v1/core/sched/scheduler.py",
    "vllm/v1/core/single_type_kv_cache_manager.py",
    "vllm/v1/request.py",
)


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


def run():
    sys.path.insert(0, "/model")
    import adapter

    paths = []
    for relative in FILES:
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
            result[key]["resume"] = cached.all_token_ids[key]
        return result

    def request_state(request):
        if request.status == adapter.RequestStatus.PREEMPTED:
            return "preempted"
        return state(request)

    adapter.work_rows, adapter.state = rows, request_state
    for line in sys.stdin:
        if not adapter.exercise(json.loads(line)):
            break


if __name__ == "__main__":
    run()
