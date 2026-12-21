"""Read-only instrumentation for the vLLM V1 CPU scheduler task.

Only the isolated interpreter imports the engine. The worker receives prompts
and authorized per-batch feedback, never the acceptance criteria or future tape.
"""

import hashlib
import inspect
import json
import sys
from pathlib import Path

import torch
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    SingleTypeKVCacheManager,
    register_all_kvcache_specs,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager


def send(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def loaded():
    files = {}
    for cls in (Request, Scheduler, SingleTypeKVCacheManager):
        path = Path(inspect.getfile(cls)).resolve()
        files[str(path.relative_to("/source"))] = hashlib.sha256(path.read_bytes()).hexdigest()
    send(stage="loaded", files=files, torch=torch.__version__, python=sys.implementation.cache_tag,
         cpu=torch.version.cuda is None and torch.version.hip is None)


def scheduler(case):
    size = case["block_size"]
    model = ModelConfig(model="/model", skip_tokenizer_init=True, max_model_len=128,
                        dtype="float32", seed=case["seed"], enforce_eager=True)
    schedule = SchedulerConfig(
        policy=case["policy"], max_num_seqs=case["slots"],
        max_num_active_seqs=case["slots"], max_num_batched_tokens=case["budget"],
        max_model_len=128, is_encoder_decoder=False, enable_chunked_prefill=True,
        async_scheduling=False, watermark=0.0,
    )
    cache = CacheConfig(block_size=size, enable_prefix_caching=True)
    config = VllmConfig(model_config=model, scheduler_config=schedule, cache_config=cache,
                        device_config=DeviceConfig(device="cpu"))
    spec = FullAttentionSpec(block_size=size, num_kv_heads=1, head_size=1, dtype=torch.float32)
    # One null block is reserved by the pool and never backs a live request.
    cache.num_gpu_blocks = case["capacity"] + 1
    kv = KVCacheConfig(num_blocks=cache.num_gpu_blocks, kv_cache_tensors=[],
                       kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)])
    register_all_kvcache_specs(config)
    return Scheduler(config, kv, StructuredOutputManager(config), block_size=size)


def snapshot(engine):
    manager = engine.kv_cache_manager
    pool = manager.block_pool
    return dict(
        blocks={r.request_id: manager.get_block_ids(r.request_id)[0] for r in engine.running},
        refs={str(b.block_id): b.ref_cnt for b in pool.blocks if not b.is_null and b.ref_cnt},
        free=pool.get_num_free_blocks(),
    )


def inventory(engine):
    pool = engine.kv_cache_manager.block_pool
    return dict(usable=[b.block_id for b in pool.blocks if not b.is_null],
                reserved=[b.block_id for b in pool.blocks if b.is_null],
                free=pool.get_num_free_blocks())


def work_rows(plan):
    """Describe the runner's initial tables and append-only deltas before feedback."""
    rows = {}
    for row in plan.scheduled_new_reqs:
        (blocks,) = row.block_ids
        rows[row.req_id] = dict(start=row.num_computed_tokens, added=blocks,
                                prompt=row.prompt_token_ids)
    cached = plan.scheduled_cached_reqs
    if cached.resumed_req_ids:
        raise ValueError("Resumption outside the synchronous task")
    for key, start, groups, cursor in zip(
        cached.req_ids, cached.num_computed_tokens, cached.new_block_ids,
        cached.num_output_tokens, strict=True,
    ):
        if key in rows:
            raise ValueError("Duplicate runner row")
        (blocks,) = groups if groups is not None else ([],)
        rows[key] = dict(start=start, added=blocks, cursor=cursor)
    return rows


def state(request):
    """Map engine lifecycle codes onto the task's terminal and queue states."""
    return {
        RequestStatus.FINISHED_ABORTED: "abort", RequestStatus.FINISHED_LENGTH_CAPPED: "length",
        RequestStatus.WAITING: "waiting", RequestStatus.RUNNING: "active",
    }.get(request.status, "unexpected")


def deliveries(replies, requests):
    emitted = {}
    for group in replies.values():
        for row in group.outputs:
            if row.request_id in emitted:
                raise ValueError("Duplicate output row")
            reason = None if row.finish_reason is None else row.finish_reason.name.lower()
            emitted[row.request_id] = [row.new_token_ids, reason]
    return dict(emitted=emitted, outputs={k: list(r.output_token_ids) for k, r in requests.items()},
                states={k: state(r) for k, r in requests.items()})


def exercise(case):
    engine = scheduler(case)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(case["block_size"], sha256)
    requests = {}
    try:
        initial = inventory(engine)
        for key, row in case["requests"].items():
            params = SamplingParams(max_tokens=row["limit"], temperature=0, ignore_eos=True)
            request = Request(key, row["prompt"], params, None, priority=row["priority"],
                              arrival_time=row["arrival_time"], block_hasher=hasher)
            requests[key] = request
            engine.add_request(request)
        batch = 0
        while engine.has_unfinished_requests() and batch < case["max_steps"]:
            batch += 1
            tag = dict(case=case["id"], batch=batch)
            plan = engine.schedule()
            counts = plan.num_scheduled_tokens
            send(**tag, stage="schedule", counts=counts, total=plan.total_num_scheduled_tokens,
                 rows=work_rows(plan), initial=initial,
                 admitted=[r.req_id for r in plan.scheduled_new_reqs],
                 computed={r.request_id: r.num_computed_tokens for r in engine.running},
                 waiting=[r.request_id for r in engine.waiting],
                 preempted=sorted(plan.preempted_req_ids or []), **snapshot(engine))
            response = json.loads(input())
            if response is None:
                return False
            ids = list(counts)
            feedback = ModelRunnerOutput(
                req_ids=ids, req_id_to_index={k: i for i, k in enumerate(ids)},
                sampled_token_ids=[response["tokens"][k] for k in ids],
            )
            cancel = response["cancel"]
            aborted = []
            confirmation = None
            if cancel is not None:
                aborted = engine.finish_requests([cancel], RequestStatus.FINISHED_ABORTED)
                confirmation = dict(state=state(requests[cancel]),
                                    live=sorted(engine.requests), **snapshot(engine))
            replies = engine.update_from_output(plan, feedback)
            send(**tag, stage="output", cancel=cancel, confirmation=confirmation,
                 aborted=[r.request_id for r in aborted], **deliveries(replies, requests),
                 **snapshot(engine))
            if not json.loads(input()):
                return False
        replies = {}
        if engine.has_finished_requests():
            final = engine.schedule()
            if final.num_scheduled_tokens or final.total_num_scheduled_tokens or work_rows(final):
                raise ValueError("Unexpected work at drain")
            empty = ModelRunnerOutput(req_ids=[], req_id_to_index={})
            replies = engine.update_from_output(final, empty)
        drained = snapshot(engine)
        reset = engine.kv_cache_manager.reset_prefix_cache()
        send(case=case["id"], batch=batch, stage="drained", live=sorted(engine.requests),
             pending=engine.has_requests(), reset=reset, restored=inventory(engine),
             **deliveries(replies, requests), **drained)
        return True
    finally:
        engine.shutdown()


if __name__ == "__main__":
    loaded()
    for task in sys.stdin:
        if not exercise(json.loads(task)):
            break
