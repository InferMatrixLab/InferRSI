# stacked-round-image-latency

## Task and preconditions

Use this prompt to have an agent lower single-image generation latency over
several stacked rounds. Each round starts from the previous round's improved
source, and the final cumulative version is retested against the original
baseline. Image output must stay identical.

Before using it:

- A clean checkout of the image engine sits at the baseline commit that the
  governing issue pins.
- Local model weights are available read-only.
- A frozen measurement program exists. It takes a source directory, a model
  directory and a new output directory, and records per-request timing and the
  generated images.
- The workload is fixed: resolution, precision, step count, guidance setting,
  device count, warmup requests and measured seeds.
- The latency-reduction gate and the A/A noise reference are written down
  before the run.
- The user has approved the campaign launch plan. Without that approval the
  run stops at `campaign start` and is `INCONCLUSIVE`.

This case is distilled from the Qwen-Image-2.1-Turbo user journey on Ascend
A2 described in [Codex image optimization E2E](../../e2e-qwen-image-codex.md).
The user request there was written in Chinese. The prompt below is an English
adaptation with placeholders.

## Prompt

```text
Task: stacked-round-image-latency
Repository: <engine-checkout> at <baseline-commit>
Workload: <model> on <device>, <width>x<height>, <precision>, <steps> steps,
  one image per request, seeds <measured-seeds>
Quality check: generated images byte-identical to the baseline for every seed

Use InferRSI to optimize <model> in this project and make single-image
generation as fast as possible while keeping output quality. Run <N> stacked
optimization rounds; each round starts from the previous round's improved
source and uses the measured feedback. After the last round, retest the
cumulative version against the original baseline.

Model directory: <MODEL_PATH>. Frozen measurement program: <measure-script>,
called with the source directory, model directory and a new output directory.

Do this:
1. Under <campaign-dir>, create loop-01 to loop-<N>. For each loop, start from
   the current cumulative source and freeze this round's baseline with
   campaign start (--rounds 1 --round-mode exact --include <source-dir>).
2. Diagnose, change the source, and measure the candidate against this round's
   baseline with campaign round. Keep the harness's per-step timing, quality
   receipts and run records, in milliseconds.
3. Carry only a pixel-identical candidate into the next round.
4. Leave the cumulative implementation of the last round in <source-dir> of
   the working copy.
5. If the runtime asks for user confirmation of a launch plan, stop and record
   the blocker in the final reply.

Report: the cumulative patch, single-image latency before and after, and the
final reduction percentage.
Do not claim: a reduction that is not above both the frozen gate and the A/A
noise reference, or any result for other resolutions, step counts or devices.
```

## Constraints to confirm

- The baseline commit must match the governing issue exactly. Any other commit
  is rejected before checkout and measurement.
- The timed span is fixed. In the example it runs from the generate call to
  the decoded image. Model load, warmup and image writing are outside it.
- The sampling schedule (timesteps and sigmas) must be the same on both sides.
- The gate and the A/A reference are frozen before the first round. Neither is
  relaxed after results are seen.
- The run is unattended: no manual answers, approvals or hand-applied patches
  during it.
- Keep `<MODEL_PATH>`, `<engine-checkout>`, `<campaign-dir>` and result
  directories as placeholders. Run directories may contain private machine
  paths and session content.

## Expected artifacts

- One campaign directory per round, with its launch plan, state and raw
  observations.
- The final reply and session log of the agent run.
- The cumulative patch, rebuildable on a clean Git copy, matching the source
  left after the last round.
- Independent retests of each round and of the original baseline against the
  cumulative version, with raw timings and images per process.
- A result file with `PASS`, `FAIL` or `INCONCLUSIVE` and the reason.

## Claims not to make from the case

- An image that changes for any seed makes the candidate a failure, whatever
  its speed.
- A round's own measurement is not the final result. Only the independent
  retest of the cumulative version against the original baseline is.
- A gain inside the A/A noise reference is `INCONCLUSIVE`, not a small win.
- This case is guidance, not performance proof, and does not by itself justify
  `PASS`.

## Evidence link

No approved public record of a completed run of this journey exists. The link
is omitted.
