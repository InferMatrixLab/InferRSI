# Continuous Lane contract pointer

Acceptance source:

`docs/reviews/issue1197-continuous-lane-offline-contract.md`

Read that document for:

- sibling placement next to `parallel_round`
- directory-digest HEAD, not git SHAs
- `measure_budget_started` charge table
- recommended globs may overlap; live ownership is the narrowed path set
- M0 `max_batch_size=1` and receipt-before-HEAD
- recover / idempotent settle rules

This playbook must not invent a different charge point or a multi-ticket M0
close.

Host operator skills on a campaign machine may add compile smoke, file locks
and process recovery. Those are caller duties. They stay 0 attempt only while
`serve` has not recorded `measure_budget_started`.
