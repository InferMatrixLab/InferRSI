# day0-checkpoint-bringup

## Task and preconditions

Use this prompt to bring a newly released checkpoint up in an existing
inference engine on day 0: get real-weight generation working, show parity
with a reference implementation, and leave a regression fixture. Performance
work, if any, comes later under its own frozen protocol.

Before using it:

- A checkout of the target engine and a complete local snapshot of the
  checkpoint exist, including every file the checkpoint's configuration
  references.
- A reference implementation is available in an isolated environment, with
  the library versions the checkpoint was released for.
- The hardware, engine version and the requests used for parity checks are
  named.
- Device execution is authorized before any target run starts.

This case is distilled from the Realtime-Venus adaptation in vLLM-Omni
described in the
[Realtime-Venus field note](../../field-notes/realtime-venus-vllm-omni.md).
It follows the `task-day-0` primary task.

## Prompt

```text
Task: day0-checkpoint-bringup
Repository: <engine-checkout> at <engine-commit>
Workload: <checkpoint> from <MODEL_PATH>, fixed parity requests <parity-requests>
Quality check: outputs match the isolated reference on <parity-requests>

Use InferRSI and enter the task with skills enter task-day-0. Start a fresh
intake record and ask me for any blocking field before a device run.

Do this:
1. Inspect the checkpoint's configuration and the reference implementation
   before changing code. Record every startup failure you actually observe.
2. Reuse existing engine components where the architecture allows. Add only
   the mapping, configuration and loader pieces that are missing. Do not copy
   model kernels.
3. Keep the checkpoint's released sampling and precision settings. Treat any
   change to them as a separate experiment, not part of bring-up.
4. Establish real-weight generation in the reference first, then in the
   engine, on the same fixed requests.
5. Compare outputs per modality with a check that can fail on wrong content,
   not only on format.
6. Add tests for each new loading path that the engine actually uses.

Report: the per-stage parity report, a supported-feature matrix, end-to-end
outputs for the fixed requests, and a replayable regression fixture.
Do not claim: full model parity, perceptual quality, long-input memory
behaviour, sustained service, or any speedup.
```

## Constraints to confirm

- The checkpoint snapshot is complete and pinned. The loader must not silently
  fetch a different configuration on an offline host.
- Library versions for the reference and the engine are recorded separately.
- Trusted remote code, if the checkpoint needs it, is an explicit decision.
- Startup and first-request timings are not used as an optimization baseline.
- A later performance experiment needs its own issue-scoped workload, quality
  gate and budget, frozen before measurement.
- Keep `<MODEL_PATH>`, `<engine-checkout>` and `<REMOTE_HOST>` as
  placeholders.

## Expected artifacts

- The intake record with confirmed inputs and remaining blockers.
- A list of observed startup failures and the fix for each one.
- The per-stage parity report against the reference.
- A supported-feature matrix: what was exercised and what was not.
- Unit tests for the new configuration and loading paths, and a regression
  fixture for the fixed requests.

## Claims not to make from the case

- Passing structural checks (for example a valid audio file) does not show
  correct content.
- Matching a few fixed samples is sample parity, not an exhaustive proof.
- A single exploratory measurement is not a performance result.
- This case is guidance, not performance proof, and does not by itself justify
  `PASS`.

## Evidence link

- Approved public record: `evidence/realtime-venus-day0/` at
  [`570c6ae310412994eac5f7c22dbf2ebcd5be2ade`](https://github.com/InferMatrixLab/InferRSI/tree/570c6ae310412994eac5f7c22dbf2ebcd5be2ade/evidence/realtime-venus-day0)
