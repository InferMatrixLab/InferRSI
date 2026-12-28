"""Task-owned telemetry for synchronous, single-engine vLLM V1 text completions."""

import json
import os
import re
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler


class S4Scheduler(Scheduler):
    """Count actual prefill iterations and simultaneous committed decode steps."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.scheduler_config.async_scheduling
                or self.vllm_config.speculative_config is not None
                or self.vllm_config.kv_transfer_config is not None
                or self.vllm_config.model_config.logprobs_mode != "raw_logprobs"):
            raise ValueError("S4 telemetry requires local synchronous raw-logprob decoding")
        self._binding = json.loads(Path(os.environ["INFERRSI_ATTEMPT_REQUEST"]).read_text())
        profile = self._binding.get("effective_config", {}).get("hardware_profile")
        if profile is not None:
            parallel = self.vllm_config.parallel_config
            if profile["parallelism"] != {
                "tp": parallel.tensor_parallel_size,
                "dp": parallel.data_parallel_size,
                "pp": parallel.pipeline_parallel_size,
                "expert_parallel": parallel.enable_expert_parallel,
            }:
                raise ValueError("vLLM parallelism differs from the frozen hardware profile")
        self._directory = Path(os.environ["S4_VLLM_TELEMETRY"])
        self._directory.mkdir(parents=True, exist_ok=True)
        self._counts = {}

    def update_from_output(self, scheduler_output, model_runner_output):
        for key in scheduler_output.finished_req_ids:
            self._counts.pop(key, None)
        current = {key: self.requests[key] for key in scheduler_output.num_scheduled_tokens
                   if key in self.requests}
        results = super().update_from_output(scheduler_output, model_runner_output)
        # In synchronous generation the first token completes prefill. Only subsequent
        # committed tokens in the same engine iteration prove concurrent decoding.
        decoded = {out.request_id for batch in results.values() for out in batch.outputs
                   if out.new_token_ids and out.request_id in current
                   and current[out.request_id].num_output_tokens > 1}
        for key, req in current.items():
            if not (match := re.fullmatch(r"cmpl-([0-9a-f]{32})-0(?:-[0-9a-f]{8})?", key)):
                continue
            chunks, overlap = self._counts.get(key, (0, 0))
            chunks += req.num_computed_tokens <= req.num_prompt_tokens
            overlap += key in decoded and len(decoded) >= 2
            if not req.is_finished():
                self._counts[key] = chunks, overlap
                continue
            self._counts.pop(key, None)
            facts = {
                "launch": self._binding,
                "request_id": match[1],
                "input_tokens": req.num_prompt_tokens,
                "output_tokens": req.num_output_tokens,
                "top_k": req.sampling_params.logprobs or 0,
                "cached_tokens": req.num_cached_tokens,
                "chunks": chunks,
                "kv_tokens": req.num_computed_tokens,
                "overlap_steps": overlap,
                "preemptions": req.num_preemptions,
            }
            # The engine has not published this terminal output to the frontend yet.
            with (self._directory / f"{match[1]}.json").open("x") as stream:
                json.dump(facts, stream)
        return results
