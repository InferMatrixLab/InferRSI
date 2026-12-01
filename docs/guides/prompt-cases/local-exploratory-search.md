# local-exploratory-search

## Task and preconditions

Use this prompt for a few exploratory optimization rounds on one local
machine when there is no acceptance issue. The goal is to learn which changes
matter and why. It does not publish a performance figure.

Before using it:

- The model runs locally on `<device>` through a named framework, and its
  default path produces stable output.
- Decoding is deterministic (for example greedy), so a changed output can be
  detected exactly.
- Two sets of prompts are chosen in advance: selection prompts and different
  holdout prompts.
- The searched plane is named. Anything that changes the model's output is
  out of scope.

This case is distilled from the Inkling 2 Mini rounds on Apple silicon
described in the
[Inkling 2 Mini field note](../../field-notes/inkling2-mini-apple-silicon.md).
The gates come from the
[scheduling RSI lessons](../../field-notes/scheduling-rsi-lessons.md).

## Prompt

```text
Task: local-exploratory-search
Repository: <model-runtime-checkout>
Workload: <model> on <device>, single stream, selection prompts
  <selection-prompts>, holdout prompts <holdout-prompts>
Quality check: token ids identical to the default path on every prompt

Run <N> exploratory rounds that search <search-plane> for faster decode.
Freeze these gates before the first run and do not change them:
- a candidate whose output tokens differ from the default path on any prompt
  is rejected;
- each candidate run is paired with a default run immediately before it,
  <pairs> pairs per candidate; score = median paired ratio;
- a difference below <no-conclusion-band> is no conclusion;
- select on the selection prompts, then report on the holdout prompts;
- "better" also needs a mechanism signal, measured separately from the speed
  screen.

Do this:
1. Read the model source and profile one decode step before proposing
   candidates.
2. Propose each round from the previous round's scores and profiles.
3. Fix the chosen candidate from the selection scores before reading holdout
   results, and record that order.
4. Compare only adjacent-paired ratios, never absolute speeds across rounds.

Report: per round, what was tried, the paired ratios with their noise range,
the mechanism measurement, and the lesson.
Do not claim: any speed, latency or memory figure, any speedup ratio, or a
PASS.
```

## Constraints to confirm

- There is no acceptance issue. The output is an unverified exploration
  record.
- The pairing rule, the no-conclusion band and the rejection rule are frozen
  before the first run.
- An earlier scorer version's verdicts are superseded when the rules change.
  The raw ratios stay unchanged.
- A candidate with an error, fewer pairs than required or a failed revert is
  `INCONCLUSIVE`.
- Keep `<model-runtime-checkout>` and `<MODEL_PATH>` as placeholders.

## Expected artifacts

- Per-round score records with raw paired ratios.
- Mechanism measurements for any candidate called better.
- A short write-up of what each round tried and learned, and what was not
  established.

## Claims not to make from the case

- One machine, one build and one stream do not generalise to other machines,
  batching, concurrency or long inputs.
- Identical tokens on the tested prompts do not prove bit-exactness for every
  input.
- Selection and holdout read in the same session are exploratory data, not a
  held-out confirmation.
- This case is guidance, not performance proof, and does not by itself justify
  `PASS`.

## Evidence link

No approved public record exists for this exploration. The link is omitted.
