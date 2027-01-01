# Optimization

Apps converts validated, bounded evidence to inputs owned here. The functions
have no session access or side effects. See the [module boundary](../../../docs/guides/module-layout.md#optimization).

## Baseline diagnostics

`performance.diagnose(Baseline)` returns a `Diagnosis`. With
`INFERRSI_AGENT_GUIDANCE=1`, check `agent_guidance.performance_diagnostics`
when `session start` establishes a command project or packaged baseline.
A sequential project gets this view from `session baseline`. Guidance alone
preserves the original top-level fields. With `INFERRSI_AGENT_TRACE=1` as
well, the original result remains in `receipt`. Neither an extra status call
nor trace recording is required. See the [runtime protocol](../../../docs/guides/plugins/runtime-protocol.md).

The first operator by aggregate duration is a place to inspect. Its calls can
overlap, have different inputs or fall outside the scored window. Check the
call sites and dependencies before proposing a change. The upper bound on
savings stays unknown. If the capture is missing or stale, start with a stage
breakdown for the current objective. The caller still supplies its own measured
diagnosis. The assessment, budget and independent Final are unchanged.

Exercise the three delivery paths with
`pytest tests/apps/test_baseline_diagnostics.py`.

## Before the first edit

For a command project or managed benchmark, enable guidance and register the
usual measurement summary with `session diagnose`. Look in
`agent_guidance.optimization` for the source digest, diagnosis ID, reference
epoch, objective and assessment. An aggregate alone prompts a call-site check.
No method is inferred from an operator name.

An agent with specific observations can use a single JSON object in the
existing UTF-8 `--evidence` file. This example assumes an unversioned project
and synthetic costs. Supply the actual retained source digest. For sequential
projects use the current integer epoch. Keep a measurement reference in the
bottleneck description and a local site key in each entry.

```json
{
  "optimization": {
    "schema_version": 1,
    "source_sha256": "<retained source sha256>",
    "reference_epoch": null,
    "candidates": [{
      "method": "loop_reuse",
      "site": "layer.prepare",
      "validation_seconds": 10,
      "check_seconds": 1,
      "facts": {
        "executed": true,
        "editable": true,
        "quality_compatible": true,
        "repeated_calls": true,
        "unchanged_inputs": true,
        "unchanged_parameters": true,
        "unchanged_mask": null,
        "same_branch": true,
        "no_alias_writes": true,
        "reset_per_invocation": true
      }
    }]
  }
}
```

Here the first check is mask stability. A false value drops the trial. A
confirmed invariant allows a single comparison within each invocation. Reset
on the next invocation. These facts are declarations from the caller. Guidance
cannot verify the execution graph or predict net time saved.

- Require evidence of execution, edit permission and quality compatibility for
  each trial. Use true, false or null for each fact. Omitted facts stay unknown.
  Use distinct optional `site` identifiers (letters, digits, dot, hyphen or
  underscore) for separate call sites of a method.
- `adjacent_batch` needs `simultaneously_ready`, `serial_backlog`, `shared_limits`,
  `per_item_options`, `output_order_preserved` and `sampling_contract_permits`.
  Compare a pair and check first response and tail latency.
- `projection` needs `already_packed` false and `covered`, `shared_input` and
  `compatible_weights` true. Absence from a partial profile cannot settle these
  facts.
- Provide positive `validation_seconds` for a complete trial. Optional
  `check_seconds` covers all missing facts. The check plus validation must fit
  in the remaining search window after the Final reserve. When a ready
  alternative exists, the check must be cheaper than that trial and leave time
  to run it if the check fails.
- Prefer work known to be on the critical path (`on_critical_path`) and then
  lower total verification cost. At equal cost prefer a ready trial. Inspect
  `considered` for confirmed values, blockers and missing evidence. When sites
  tie, the agent chooses between the preferred sites.
- Only a complete `window_seconds` with `complete_window` and `other_work_fixed`
  true supplies a saving bound. For measured sequential projects minimizing
  seconds, compare it with both the current round minimum and the Final gap.
  The former uses the current comparison parent and the cumulative limit
  against the initial reference. A percentage Final target uses that initial
  reference, including after refresh. If a gap falls between two decimal
  float values, the minimum window uses the first value that covers it.
  A window exactly equal to the gap qualifies. The larger bound tests a single change
  against the objective. A smaller change can still be useful in combination.
  Reaching a bound guarantees neither a passing measurement nor a Final result.
  Paired speedup scores cannot supply a time threshold.
- An expired reference, a missing required guard anchor or a stale source
  cannot supply an action. Check existing guard facts without running a probe.
  After refresh, use the proposal slot selected by Harness. Unsupported structured
  evidence, duplicate keys or conflicting declarations leave the original
  registration intact.

An authorized decision Read can refine the initial call-site check. The
revision and declared dimensions identify what to verify locally. Start with
the first eligible mechanism. Prefer a later one only when it preserves every
declared constraint and adds a dimension to check. Keep ties and incomparable
scopes in delivery order. This comparison cannot establish a speedup. A mechanism
shown for a backend cannot establish engine support. An action with restrictions,
an analogy, a warning on that item or an incomplete delivery cannot qualify.
The caller still has to perform required Reads. No recommendation alters Find,
authorizes a new operation or records adoption.

Run `pytest tests/optimization tests/apps/test_pre_edit_advice.py` to exercise
one-condition counterexamples, cost boundaries and both delivery audits.

## After settlement

On the current committed round, Apps passes the actual selection, quality
result, measurement availability, profile freshness and remaining budget to
`advise`. The assessment is optional. The session still owns every decision.
The autonomous host receives it on an eligible traced result.
A guidance-only host can request it on a synchronous round with
[`INFERRSI_AGENT_SETTLEMENT_ADVICE=1`](../../../docs/guides/plugins/runtime-protocol.md#optimization-components).
This presentation option never changes the plan.

- Check correctness first if quality failed. Missing quality stays unknown.
- If a multistage pre-check rejected the attempt before execution, address
  its feedback first. The recorded rejection cannot establish a speedup.
- If the scored value is missing, check the measurement. A performance gate
  can reject a candidate before its quality is measured.
- If the incumbent stays, compare the attempt with the retained value and
  check whether added work or overlap offset the local saving. A passing
  candidate can still lose this comparison.
- After an advance, check the new limiting dependency. A current search
  profile needs the complete current binding. An older aggregate cannot
  establish the residual bottleneck.
- Without search budget or a permitted next step the assessment keeps the
  result and returns `advice: null`. For a matched current attempt, the
  receipt caps the remaining time. The CLI checks the search cutoff after
  verification, under the journal writer lock before append and again before
  presentation. Each check includes the Final reserve and service profiling
  credit. The original receipt and verdict stay intact.
- If a receipt had search budget but the window closes before append, the
  journal reserves no settlement key. A fresh wait that already reports
  exhausted budget can still offer one no-action assessment. If a concurrent
  profile then credits time, the same attempt and reference can offer one
  action. Its original key blocks both kinds of later offers. The separate
  no-action key only blocks a repeat of that assessment. Both decisions use
  the same locked journal read. Old keys remain binding.
- If a timely action loses its window after admission, the assessment stays
  visible with `action_withdrawn: true`, `advice: null` and no search step.
  This consumes the action key even after a previous no-action assessment.
  A valid independent Final can remain when only the clock expired. If the
  campaign changed, remove all old actions. The journal records the proposal
  at admission. It cannot confirm display by the host.

Use the reported units. Project comparisons report relative percentages against
the parent and initial references where available. Service feedback uses the
active stage's primary ranking objective and its change basis. Consult the
original assessment for every other metric and for the verdict. No estimate
becomes a measured saving. Final remains independent.
