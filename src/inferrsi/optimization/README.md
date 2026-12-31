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
