# MiniMax-H3: rejected directions to check before retrying

Scope: MiniMax-H3 T2VA on four accelerators, Ascend 910B and NVIDIA H200.
The [structured record](h3-rejected-directions.json) owns identity, sources,
scope and the typed findings; this document repeats its observations for a
reader. Four pull requests own the observations:

- [vllm-omni#11761](https://github.com/vllm-project/vllm-omni/pull/11761) (merged)
  for the Ascend 50-step layout and the cross-engine comparison.
- [vllm-omni#11977](https://github.com/vllm-project/vllm-omni/pull/11977) (open)
  for the 8-step GPU recipe and its memory baseline.
- [vllm-omni#11903](https://github.com/vllm-project/vllm-omni/pull/11903) (open)
  for the fused fc1 dispatch condition.
- [vllm-omni#11902](https://github.com/vllm-project/vllm-omni/pull/11902) (open)
  for the H200 cache-budget row carried by this case.

The final campaign result belongs to the retained stack, not to these rejected
directions. No source experiment is rerun here, and no direction is ruled out
permanently.

| Direction | Recorded observation and disposition | Suggested revisit condition and first check |
| --- | --- | --- |
| Serve the 50-step workload with the DLO host-resident recipe | 3413.09 s end to end for one cold request on the same four cards, about 65 s per denoising step. Rejected: the resident layout fits the 60.96 GiB those cards expose once the adaLN projections stay on the host, and that removes the per-step transfer. | Only if the resident layout stops fitting the card. Then re-measure residency and per-step time before switching. |
| Run the 8-step GPU CI case without HSDP | 2.1 % faster (29.6681 s to 29.0378 s; the current recipe repeated at 29.6487 s), but peak memory per card rises from 47.4 GiB to 64.4 GiB, about 40 % above the case's H100 peak-memory baseline of 45849 MiB at the 10 % tolerance of `--assert-baseline`. | Give the case its own baseline bucket on the hardware it runs on, or re-measure on H100 to set one. An H200-derived memory estimate does not set an H100 baseline. |
| Credit a fused fc1 kernel on a recipe that keeps the baseline layout | Under HSDP with compilation the kernel is not dispatched and the output is bit-identical to base, so that recipe cannot attribute anything to it. The same body reports only a small stable gain in the regional-compile row where the kernel runs. | Record the dispatch decision for the recipe under test before measuring; credit the kernel only where it executes. |
| Compare vLLM-Omni and SGLang end to end on the same NPU attention operator | 257.40 s end-to-end request latency (vLLM-Omni, 50 iterations; 249 s denoising separately) against 250.12 s (SGLang, 49 iterations), +2.91 %. The iteration counts differ, so total time is not comparable; the source-reported denoising time per iteration is 4.99 s and 4.71 s (not end-to-end time divided by step count). | Match step counts and request parameters, then compare per-iteration denoising time and attribute the same operator on both sides. |
| Apply the adaLN projection cache budget on a recipe that already keeps those weights resident | On 4× H200 with the HSDP 8-step CI recipe the change moved 29.777 s and 29.793 s to 29.705 s (−0.24 %, inside the run-to-run spread). HSDP keeps the AdaLN weights resident, so a larger projection cache has nothing to hold. The gain belongs to recipes that stage the weights per step, recorded in `vllm_omni.ascend.diffusion.minimax_h3_adaln_cache_budget`. | Only when the recipe stages the offloaded weights on later steps. Check the resident set and the step coverage before sizing the budget. |

This is the first rejected-direction case filed as `backend: common`. The rows
genuinely span Ascend and CUDA; splitting them per backend would duplicate the
shared DLO and cross-engine rows.

The last column is a proposed diagnostic procedure, not an observed root cause
or permission to reopen the campaign. A new revision, workload or hardware
requires its own frozen controls and quality gate.
