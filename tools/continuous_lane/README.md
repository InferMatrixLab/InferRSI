# Continuous Lane (reference runtime)

Implements https://numberwan.github.io/campaign-continuous-lane-flow.html
steps **01–12** for InferRSI [#1197](https://github.com/InferMatrixLab/InferRSI/issues/1197).

This is **not** sync `parallel_round`. Lanes keep taking tickets while siblings
measure; merge drains a better-queue with **one stacked measure** (flowchart
default). Contract M0 = `max_batch_size=1` + mandatory stale re-measure.

| Step | Runtime |
|------|---------|
| 01 HEAD | `ledger.write_head` / `heads/head_NNNN` |
| 02 Dispatcher | `ContinuousLaneCampaign.run` issue loop |
| 03 Ticket | `Ledger` JSONL + `tickets/*.json` |
| 04 Budget | `budget_spent` / `budget_total` stop |
| 05 Fork | `trees.fork_tree` from current HEAD |
| 06 Edit | per-lane `edit(work, lane_id, globs, kwargs)` |
| 07 Measure | per-ticket `measure(work)` (no barrier) |
| 08 Lane result | better → `_pending_better` queue |
| 09 Drain batch | `merge.drain_batch` |
| 10 Stack + once measure | `stack_onto_head` then one `measure` |
| 11 Merge HEAD | promote stacked tree → new HEAD gen |
| 12 Budget stop | exit when budget spent and queues empty |

## Quick smoke

From the InferRSI repo root:

```bash
PYTHONPATH=tools python -m continuous_lane.cli smoke --campaign-dir /tmp/cl-smoke --budget 6
PYTHONPATH=tools python -m unittest continuous_lane.tests.test_continuous_lane -v
```

`smoke_proof.json` must show `no_barrier_observed: true`.

## Layout

```
tools/continuous_lane/
  ledger.py      # HEAD + tickets + JSONL
  trees.py       # digest / fork / stack / glob overlap
  merge.py       # compatible select + drain + once-measure
  runtime.py     # campaign loop (01–12)
  smoke_demo.py  # toy costs proving continuity
  cli.py         # smoke | run | status
```

Callers pass real `edit` / `measure` (e.g. Ascend image gate). Keep
model-specific keys in the caller, not in this package.
