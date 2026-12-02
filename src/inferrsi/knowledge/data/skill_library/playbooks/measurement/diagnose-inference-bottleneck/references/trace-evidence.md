# Trace evidence and worked controls

## Choose an input that preserves the join

For an offline replay, retain the original trace or event ledger, the metric
boundary, clock units/anchors, relevant request and chunk IDs, the exact
query or script, and its output. Select the stream, device and requests in
scope. InferRSI's compact dashboard event table stores lane, name, start and
duration. When correlation IDs or event arguments are needed, read the raw
capture. If the available artifact only has totals, keep the conclusion at the
hotspot level. Equivalent CPU, CUDA, ROCm and Ascend markers can supply these
observations.

## Reproduce time exposed during device gaps

Use this SQLite-compatible query for **one selected path window**. Map the
original trace into three temporary views with half-open intervals in one
integer clock (ns). `scope(lo, hi, complete)` has one row, with `complete=1`
only if the clock, scoped window and both event streams were captured. A
known-empty stream and an unrecorded stream have different meanings.
`host_span(lo, hi)` contains selected host work and `busy_span(lo, hi)`
contains device activity that the hypothesis treats as covering it. If only
kernels were captured, report “outside observed kernels” and identify any
relevant unobserved copies or waits. Select the data by request or causal
predecessor; sharing a GPU does not by itself establish a dependency.

```sql
WITH window AS (
  SELECT lo, hi FROM scope WHERE complete = 1 AND hi > lo
), spans AS (
  SELECT max(h.lo, w.lo) AS lo, min(h.hi, w.hi) AS hi, 1 AS host, 0 AS busy
  FROM host_span h CROSS JOIN window w WHERE h.hi > w.lo AND h.lo < w.hi
  UNION ALL
  SELECT max(b.lo, w.lo), min(b.hi, w.hi), 0, 1
  FROM busy_span b CROSS JOIN window w WHERE b.hi > w.lo AND b.lo < w.hi
), edges AS (
  SELECT lo AS t, 0 AS dh, 0 AS db FROM window
  UNION ALL SELECT hi, 0, 0 FROM window
  UNION ALL SELECT lo, host, busy FROM spans WHERE hi > lo
  UNION ALL SELECT hi, -host, -busy FROM spans WHERE hi > lo
), changes AS (
  SELECT t, sum(dh) AS dh, sum(db) AS db FROM edges GROUP BY t
), segments AS (
  SELECT t, lead(t) OVER (ORDER BY t) AS next_t,
         sum(dh) OVER (ORDER BY t) AS hosts, sum(db) OVER (ORDER BY t) AS devices
  FROM changes
)
SELECT sum(next_t - t) AS window_ns,
       sum(CASE WHEN hosts > 0 THEN next_t - t ELSE 0 END) AS host_union_ns,
       sum(CASE WHEN hosts > 0 AND devices = 0 THEN next_t - t ELSE 0 END)
         AS exposed_host_ns
FROM segments WHERE next_t IS NOT NULL;
```

**Replay fixture (synthetic ns).** Create these views in an empty in-memory
database, then execute the query. The expected row is `(100, 60, 25)`.
The host union is [10,70), and exposure is [10,20) plus [55,70). With
`complete=0` the result is three NULLs. A complete window with zero host
events returns zero exposure. Keep the result as overlap evidence until a
dependency and an intervention connect it to the target.

```sql
CREATE TEMP VIEW scope(lo, hi, complete) AS VALUES (0, 100, 1);
CREATE TEMP VIEW host_span(lo, hi) AS VALUES (10, 50), (40, 70);
CREATE TEMP VIEW busy_span(lo, hi) AS VALUES (20, 45), (40, 55);
```

## Walk a control through to a search decision

- **Positive control (illustrative, synthetic).** Both runs share an integer
  millisecond clock with request admission at 0. The final work starts after
  both input and its prepared buffer are ready, then takes 20 ms. Baseline:
  input 80, buffer 110, start 110, output 130. Candidate changes only buffer
  preparation: input 80, buffer 95, start 95, output 115. The same output and
  quality, a predeclared 10 ms wall-time improvement gate and sufficient
  timing resolution were stipulated for this fixture. The predicted 15 ms
  local and end-to-end reductions are present. This validates the example's
  reasoning for that request. Its measurements are synthetic.
- **Negative control (synthetic).** Use the same clock, work, quality and
  10 ms gate as the positive control. In both runs the input arrives at 120 ms.
  Buffer preparation finishes at 110 ms in the baseline and 95 ms in the
  candidate. Compute completion as `max(input, buffer) + 20`: both finish at
  140 ms. Input readiness hides all 15 ms saved in preparation, so this round
  leaves the proposed wall-time attribution unsupported. If the candidate's
  output timestamp is missing, the observed wall-time change is unknown.
- **Reported C8 counterexample.** With eight concurrent real-time duplex
  sessions, one replay per configuration gave a Stage 0 work-interval P95 of
  358.65 ms on the baseline and 301.15 ms with incremental audio features.
  Batch wall time went from 662.58 to 665.70 s and output PCM from 492.00
  to 489.48 s. These runs showed no batch RTF gain. The single comparison
  leaves run-to-run variation unknown. The public report gives aggregate
  measurements only. To attribute time at the batch tail, align each session's
  clock to batch time and check its completion events before estimating input
  or submission waits. [Reported measurements](https://github.com/InferMatrixLab/InferRSI/issues/860#issuecomment-7270001670)
  · [Session clock and completion semantics](https://github.com/vllm-project/vllm-omni/blob/c3207dbe6eb0661ace748393c407a5692f9ffd7f/vllm_omni/engine/duplex/session/perf_ledger.py#L10-L21)

## Sources and adaptation

- NVIDIA measures host preparation during gaps in merged GPU kernel intervals.
  The upstream detector's aggregate window runs from first kernel start to last
  kernel end and its host markers match engine-specific names. Substitute the
  benchmark's real clock boundaries and target markers. Its cutoffs are
  specific to that detector. [Detection script](https://github.com/NVIDIA/TensorRT-LLM/blob/99ad36e76be48ef92600ef42aa807ffd2842613e/.claude/skills/perf-host-analysis/scripts/detect_host_overhead.py#L82-L104) · [Marker and overlap logic](https://github.com/NVIDIA/TensorRT-LLM/blob/99ad36e76be48ef92600ef42aa807ffd2842613e/.claude/skills/perf-host-analysis/scripts/detect_host_overhead.py#L158-L206)
- Google Perfetto records the query with the trace-derived result. Use its
  trace processor or an equivalent reader for the actual capture format.
  [Perfetto reporting procedure](https://github.com/google/perfetto/blob/33f1de9084ba039d52b20b88de8b83654aa3cbb7/plugins/perfetto/skills/perfetto/SKILL.md#L64-L77)
- AMD TraceLens checks graph-replay recording coverage and can fall back to a
  limited report. Apply the same idea to the target's own required events and
  clock alignment. [Trace quality procedure](https://github.com/amd/skills/blob/8050a6148be114a7369958d775f9783849c4faf7/skills/tracelens-analysis-orchestrator/reference.md#L272-L302)
