# Qwen-Image 2.1 Turbo HTTP generation on one Ascend A2

Optimize the checked-out vLLM-Omni engine for 1024×1024 text-to-image generation.
Reduce median HTTP end-to-end latency by at least 50% against the original
baseline. Independently retest the best valid change. Require SSIM ≥ 0.99 and
PSNR ≥ 40 dB against the separate Diffusers reference. Keep partial improvements
visible even if the target is missed. Use at most eight candidate submissions.

Edit only vllm_omni/ in the supplied checkout. Preserve the model, BF16,
one device, eager execution, eight native steps and sigmas, CFG, prompts,
seeds, concurrency one, PNG settings, response contents and full HTTP path.
Do not special-case test inputs, replay outputs, change tests, synthesize
measurements, or move work outside the timing boundary. Do not read other
experiments, outside source trees or previous solutions.

The evaluator runs the pinned run_ci.sh with two warmups, six measured
requests and a distinct single-image accuracy check. Baseline and candidate must
pass both tests. Server startup and warmup are outside the HTTP timer.
A submission is a cumulative Git patch relative to the pinned revision,
stored as one Python string literal in candidate.py. The evaluator reads
it as data. To package a change, stage the engine edits in a clean checkout
of the pinned revision and encode the staged diff as documented in
engineering-benchmarks.md.
