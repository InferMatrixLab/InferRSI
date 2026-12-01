# service-reuse-decode-latency

## Task and preconditions

Use this prompt to search for source changes that lower decode latency (time
per output token) of a running inference service, using a managed
service-reuse campaign. Each attempt starts its own service, measures it under
a frozen protocol, and checks a quality task on the same service.

Before using it:

- The engine source is a Git checkout, and the declared project inputs are
  committed. The source commit stays available for the whole campaign.
- A protocol JSON exists for the
  [service-reuse campaign](../service-reuse-campaigns.md#prepare-the-protocol):
  conditions, `precheck`/`service`/`ready`/`warmup`/`measure`/`quality`/`stop`
  commands, sampling, scenarios, objectives with explicit gain and regression
  limits, ranking, and a quality gate. Every threshold is written down before
  the search starts.
- A noise reference exists: a few fresh baseline-against-baseline (A/A)
  launches, so that round margins are larger than run-to-run spread.
- The user has authorized device execution on `<device-pool>` and has set the
  time budget.
- The knowledge sources the agent may read are named.

This case is distilled from the DeepSeek V4.1 Flash campaign on Ascend 910C
described in the
[DeepSeek V4.1 Flash field note](../../field-notes/deepseek-v41-flash-service-reuse.md).
The launch request there was short. The protocol carried the detail.

## Prompt

```text
Task: service-reuse-decode-latency
Repository: <engine-checkout> at <baseline-commit>
Workload: <input-tokens>/<output-tokens> at concurrency <C-low>, <C-mid>, <C-high>
Quality check: <quality-task> on a fixed <N>-item subset, floor <quality-floor>

Use service reuse in the authorized environment with the protocol at
<protocol.json>. Do not change the protocol, the workload or the thresholds.

Do this:
1. Collect profiling data on the baseline service as the protocol's profile
   command defines, and export <profile-scope> (for example one expert-parallel
   rank per data-parallel group).
2. Enable knowledge retrieval from <knowledge-sources> and use it together
   with the profiles to plan candidates.
3. For each candidate, pursue substantive optimizations that combine changes
   across the bottlenecks the profiles show, not one small tweak at a time.
4. Rank in the order <ranking>. A candidate that passes becomes the parent of
   the next round. Do not stop early because the target is reached.
5. Reserve <final-reserve> of the <time-budget> budget for a fresh final
   retest of the selected candidate against the fixed baseline.

Report: per-round decisions with parent, change summary, decode latency per
workload and quality score; the cumulative patch against <baseline-commit>;
the final retest against the fixed baseline; the list of failed candidates.
Do not claim: end-to-end latency or throughput gains, formal acceptance of
<acceptance-issue>, or results on other hardware or workloads.
```

## Constraints to confirm

- The protocol, workload, quality subset, ranking and every gain and
  regression limit are frozen before the first round. The agent does not edit
  them.
- The decode-latency definition is fixed in the protocol: which timestamps
  start and end the measured span, and how requests are aggregated.
- Profiling runs use separate waves, outside the timed waves.
- The time budget includes A/A launches, the final retest and cleanup.
- Keep these as placeholders until the run: `<engine-checkout>`,
  `<baseline-commit>`, `<protocol.json>`, `<device-pool>`, `<REMOTE_HOST>`,
  `<MODEL_PATH>`. Inject credentials at run time. Do not put them in the
  protocol or the prompt.

## Expected artifacts

- The frozen protocol and the A/A noise summary, which explain the round
  margins.
- A trial index of every candidate, including failures, with the parent each
  one was compared against.
- The cumulative patch from the baseline commit to the selected candidate.
- The final retest record: decode latency per workload and the quality score,
  taken from the same final service.
- Profiles kept as artifacts. They explain candidate choices but do not decide
  them.

## Claims not to make from the case

- The example campaign's percentages are not a target or an expected result
  for another model, engine or device.
- An independent service-reuse run is not formal acceptance. Acceptance
  belongs to the acceptance issue that owns the pins and gates.
- A lower decode latency does not show lower end-to-end latency or higher
  throughput.
- This case is guidance, not performance proof, and does not by itself justify
  `PASS`.

## Evidence link

- Approved public record: `evidence/deepseek-v41-flash-service-reuse-20261124/`
  at [`570c6ae310412994eac5f7c22dbf2ebcd5be2ade`](https://github.com/InferMatrixLab/InferRSI/tree/570c6ae310412994eac5f7c22dbf2ebcd5be2ade/evidence/deepseek-v41-flash-service-reuse-20261124)
