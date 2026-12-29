"""One isolated scheduler endpoint. The host sends submitted code only after preparation."""

import json
import sys
from pathlib import Path
from time import monotonic, monotonic_ns


def prepare(shape):
    """Build an offline, decoder-only model description without weights or a tokenizer."""
    if shape is None:
        return None, monotonic()
    from inspect import signature

    sys.path.insert(0, "/deps")
    import torch

    # Import the installed dependencies before the submitted module becomes visible.
    import vllm.v1.core.sched.scheduler
    from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request
    from vllm.v1.structured_output import StructuredOutputManager

    # Old V1 runners require an explicit index. Newer schedulers derive it from req_ids.
    needs_index = "req_id_to_index" in signature(ModelRunnerOutput).parameters
    imported = monotonic()
    config = dict(shape, model_type="llama", architectures=["LlamaForCausalLM"])
    Path("/tmp/config.json").write_text(json.dumps(config), encoding="utf-8")
    model = ModelConfig(
        model="/tmp",
        skip_tokenizer_init=True,
        enforce_eager=True,
        dtype="float16",
        generation_config="vllm",
        max_model_len=shape["max_position_embeddings"],
    )

    def start(job):
        size, blocks = job["block_size"], job["blocks"]
        limits = job["scheduler"]
        sched = SchedulerConfig(
            max_model_len=model.max_model_len,
            max_num_seqs=limits["max_num_seqs"],
            max_num_batched_tokens=limits["max_num_batched_tokens"],
            long_prefill_token_threshold=limits["max_seq_prefill_tokens"],
            enable_chunked_prefill=limits["enable_chunked_prefill"],
            is_encoder_decoder=False,
            async_scheduling=False,
        )
        cache = CacheConfig(block_size=size, enable_prefix_caching=limits["enable_prefix_caching"])
        cfg = VllmConfig(
            model_config=model,
            scheduler_config=sched,
            cache_config=cache,
            device_config=DeviceConfig(device="cpu"),
        )
        cache.num_gpu_blocks = cfg.cache_config.num_gpu_blocks = blocks
        spec = FullAttentionSpec(
            block_size=size,
            num_kv_heads=shape["num_key_value_heads"],
            head_size=shape["head_dim"],
            dtype=torch.float16,
        )
        kv = KVCacheConfig(blocks, [], [KVCacheGroupSpec(["attention"], spec)])
        manager = StructuredOutputManager(cfg)
        # Use the engine's native automatic prefix cache for the M/P token prefix.
        prefix = None
        if cache.enable_prefix_caching:
            fn = get_hash_fn_by_name(cache.prefix_caching_hash_algo)
            init_none_hash(fn)
            prefix = get_request_block_hasher(size, fn)

        package = vllm.v1.core.sched
        filename = "/work/vllm/v1/core/sched/scheduler.py"
        name = package.__name__ + ".scheduler"
        # Search the isolated copy first even when a dependency imported the stock scheduler.
        package.__path__.insert(0, str(Path(filename).parent))
        sys.modules.pop(name, None)
        from vllm.v1.core.sched.scheduler import Scheduler

        module = sys.modules[name]
        scheduler = Scheduler(cfg, kv, manager, size)
        if module.__file__ != filename or scheduler.schedule.__code__.co_filename != filename:
            raise ValueError("Unbound scheduler")

        seen = set()

        def decide(state):
            for row in state["waiting"]:
                key = row["id"]
                if key in seen:
                    continue
                seen.add(key)
                group, shared = job["prefixes"][str(key)]
                tokens = [group] * shared + [key + 32] * (row["input_tokens"] - shared)
                params = SamplingParams(max_tokens=row["output_tokens"], ignore_eos=True)
                scheduler.add_request(Request(str(key), tokens, params, None, block_hasher=prefix))
            start_ns = monotonic_ns()
            output = scheduler.schedule()
            schedule_ns = monotonic_ns() - start_ns
            occupied = blocks - scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
            counts = output.num_scheduled_tokens
            ids = list(counts)
            requests = [scheduler.requests[key] for key in ids]
            prior = [req.num_computed_tokens - counts[req.request_id] for req in requests]
            # A completed prefill and each decode step emit one synthetic token.
            sampled = [[1] if r.num_computed_tokens == r.num_tokens else [] for r in requests]
            result = dict(req_ids=ids, sampled_token_ids=sampled)
            if needs_index:
                result["req_id_to_index"] = {key: i for i, key in enumerate(ids)}
            scheduler.update_from_output(output, ModelRunnerOutput(**result))
            return dict(
                batch=[[int(key), counts[key]] for key in ids],
                computed=prior,
                occupied=occupied,
                schedule_ns=schedule_ns,
                preempted=[int(key) for key in output.preempted_req_ids or ()],
            )

        return decide, filename

    return start, imported


def run(start, job, reply):
    if start:
        decide, path = start(job)
    else:
        path = "/work/policy.py"
        from policy import decide_step

        decide = decide_step
    reply(path)
    for line in sys.stdin:
        reply(decide(json.loads(line)))
