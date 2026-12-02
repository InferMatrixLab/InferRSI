---
name: diagnose-inference-bottleneck
description: Attribute an inference latency, throughput or batch RTF limit to a measured dependency. Use when a profile shows a hotspot but its impact on the target metric is uncertain, or a candidate improves a local signal without moving the objective.
metadata:
  inferrsi: |
    {
      "schema_version": 1,
      "profile": "local-skill-v1",
      "kind": "skill",
      "status": "candidate",
      "origin": [
        "internal",
        "external"
      ],
      "tags": [
        "performance",
        "profiling",
        "bottleneck",
        "critical-path",
        "backpressure",
        "trace",
        "inference"
      ],
      "empirical_validation": "not_run",
      "applicability": {
        "scope": "Attribute a measured inference latency, throughput or ratio metric to a resource, stage or dependency under a frozen workload.",
        "prerequisites": "A target metric and its measurement boundaries, plus profile events, queue samples or a measured constraint.",
        "input_contract": "Protocol, observed metric, evidence with event identity and clock basis, and comparable control results when available.",
        "produced_artifact": "A replayable evidence summary with attribution status, headroom assumptions, a falsifiable prediction and a next search action.",
        "refusal_point": "Keep the cause unresolved if the target dependency, clock alignment, delivered work or intervention cannot be established."
      },
      "recommendations": [
        "Work top-down: choose the objective, find the time hotspot by coarse profile, then add nested scopes and metrics before attributing cost.",
        "Classify the costliest scope as host, communication or device execution, then confirm every hypothesis with one new controlled measurement."
      ],
      "validation_plan": [
        "Replay the interval query on the supplied synthetic example and inspect its event boundary arithmetic.",
        "Check that a shorter overlapped stage with unchanged end-to-end time stays unsupported, and that a missing endpoint leaves attribution unresolved."
      ],
      "sources": [
        {
          "type": "git",
          "url": "https://github.com/NVIDIA/TensorRT-LLM",
          "commit": "99ad36e76be48ef92600ef42aa807ffd2842613e",
          "paths": [
            ".claude/skills/perf-host-analysis/scripts/detect_host_overhead.py"
          ]
        },
        {
          "type": "git",
          "url": "https://github.com/google/perfetto",
          "commit": "33f1de9084ba039d52b20b88de8b83654aa3cbb7",
          "paths": [
            "plugins/perfetto/skills/perfetto/SKILL.md"
          ]
        },
        {
          "type": "git",
          "url": "https://github.com/amd/skills",
          "commit": "8050a6148be114a7369958d775f9783849c4faf7",
          "paths": [
            "skills/tracelens-analysis-orchestrator/reference.md"
          ]
        }
      ],
      "references": [
        "references/trace-evidence.md"
      ],
      "provenance_readsets": [
        "references/trace-evidence.md"
      ],
      "limitations": [
        "A trace overlap is descriptive. Confirm a mechanism under the target workload before crediting an end-to-end gain."
      ]
    }
---

# Diagnose an inference bottleneck

A bottleneck limits a named metric under specific workload, output, quality and
resource conditions. Work top-down from the service objective to the kernel, and
confirm every attribution with a new measurement: a faster kernel is not a faster
service. At baseline, produce a candidate explanation and the observation that
would disprove it, then revisit it after a controlled round.

## 1. Choose the objective

Fix one target metric and its boundaries before opening a profiler: throughput,
TTFT or TPOT, with the unit, aggregation, useful output, quality oracle and clock
endpoints recorded. Separate prefill from decode; they have different limits and
profiling them together hides both. For a ratio such as batch RTF, name the
numerator and denominator for each run. Use the campaign's frozen gate, budget and
known noise. Freeze the measurement boundary with
[inference-benchmark-design](../inference-benchmark-design/SKILL.md) when the
protocol is not already fixed.

## 2. Find the hotspot

Locate where time goes before instrumenting finely. At the service level, read the
step or stage timeline and find the stage or interval that dominates the objective:
for a latency percentile inspect requests around the target quantile, for a batch
follow the last completion that controls the stop (including requests that had to
release an admission slot), for steady-state throughput compare arrival and
completion rates over a sustained window and follow backpressure to the blocked
consumer. At the process level, run one coarse profile and rank the Python call
path by self time. The result is a top-k list of costly locations; carry one or
two forward.

## 3. Add scope

Annotate the chosen hotspot with nested named scopes and decompose it into a tree
of sub-intervals, so a single expensive block resolves into its parts. Slice the
workload by condition so the scopes cover only the case under study, for example
decode only or the tail sessions that control a batch stop. Join request, chunk
and device events on a common clock or explicit anchors. Global event coverage
alone does not establish coverage at the tail; if a join, clock or endpoint is
missing, report the known subtotal and the smallest missing observation that would
distinguish the remaining causes.

## 4. Add metrics

Attach heavier metrics only to the scopes that matter, because shapes, memory
accounting and stacks each cost time: operator shapes, host (CPU) time, device
time, and memory bytes moved. For each sub-interval ask which input, queue slot,
producer, launch or device completion had to arrive last before work could
advance, and carry that dependency to the objective endpoint. Save the artifact
and event IDs, time window and a replayable extraction with the resulting duration
or rate.

## 5. Attribute with the taxonomy

Rank the costliest scopes and classify each as host preparation, communication or
device execution.

| Dominant cost in the scope | Reading | Where to look next |
|---|---|---|
| Host (CPU) time with the device idle in the gap | Launch, input preparation or submission arrives late | Map the worker markers and the measurement window, then attribute host work exposed during device gaps |
| Device busy but kernels separated by waits | Communication, synchronization or a stream dependency | Check collective and copy overlap and stream ordering on this path |
| Kernel execution time itself dominates | Device-bound work | Continue to step 6 on this scope only |

Merge overlapping intervals in the same clock and scope before assigning elapsed
time. A real-time input pace or an admission limit can bound completion even when
the accelerator is idle; keep that combined bound separate from the time
attributable to one stage. Use
[performance-ceiling-analysis](../performance-ceiling-analysis/SKILL.md) to
compare plausible removable time or capacity against the target gap, and stop
descending a scope whose achievable headroom is smaller than the gap.
[Trace evidence and worked controls](references/trace-evidence.md) includes an
executable overlap query, its scope and the upstream methods.

## 6. Go into the kernel

Only for a scope attributed to device execution, open the exported kernel trace
and find which segment stalls most: memory traffic, work partitioning or
occupancy. Propose one falsifiable kernel-level hypothesis. This step ends with a
mechanism to test, not with a conclusion about the service metric.

## 7. Confirm with a new measurement

Re-measure every hypothesis once: a kernel or local signal that improves does not
prove the objective improved. Predict both a local observation and the metric
outcome, name a competing explanation, select one in-scope change that separates
them, and compare on the same input, load, resource, output and quality contract.
A diagnostic bypass that changes the delivered work establishes at most a
conditional bound. Use the agreed number of trials; if a small difference cannot be
distinguished from known or uncharacterized variation, record that uncertainty. If
the hypothesis is not supported, return to step 2 and re-measure another hotspot.

| Evidence in this workload | Attribution and next action |
|---|---|
| Only a baseline hotspot or coincident intervals | Candidate hypothesis. Record the competing cause and a discriminating observation. |
| The intervention changes the expected local signal and the end-to-end metric as predicted, clears the agreed gate, and preserves work and quality | Verified for this metric and load. To call it the *primary* limit, compare exposed contribution with plausible alternatives. If search continues on an adopted candidate, check the new limiting path. |
| The local mechanism changes as predicted, with comparable work and quality, but the target shows no demonstrated gain | This round did not support the proposed end-to-end attribution. Lower this candidate's priority under these conditions and inspect overlap, other queues or the next dependency. Distinguish a noisy small delta from a measured regression. |
| The local intervention missed its target, the endpoint or clock is missing, work differs, or the measurements cannot discriminate between predictions | Insufficient evidence. Name the missing marker, comparison or signal. Use the frozen campaign policy to determine candidate retention separately. |

Keep the result of each step as you work. At baseline and after a controlled
round, submit the seven results together with the UTF-8 measurement summary:

```sh
inferrsi session diagnose --directory <campaign-dir> --bottleneck '<scoped hypothesis>' \
  --evidence summary.txt --step-results steps.json
```

Use an ordered UTF-8 JSON array for `steps.json` (up to 64 KiB). Write the
observed value and its evidence location in `result`, or give the reason a
step is pending or skipped. For example, a baseline diagnosis could record:

```json
[
  {"step":"objective","status":"recorded","result":"Decode TPOT at concurrency 8, in ms per output token."},
  {"step":"hotspot","status":"recorded","result":"The longest decode interval is step 42 in worker.json."},
  {"step":"scope","status":"recorded","result":"Request 17 and worker step 42 share the same clock."},
  {"step":"metrics","status":"recorded","result":"A 3 ms host submission gap precedes device work in step 42."},
  {"step":"attribution","status":"recorded","result":"Late host submission is the candidate limit."},
  {"step":"kernel","status":"skipped","result":"The observed gap precedes kernel execution."},
  {"step":"confirmation","status":"pending","result":"Measure the effect of earlier submission on TPOT."}
]
```

After a round uses a structured diagnosis, open `diagnosis.trace.json` at the
campaign root. The outer `traceEvents` array contains one object per submitted
round in numeric order. Find the desired `round`, read `diagnoses[].bottleneck`,
then inspect that object's `traceEvents[].args.result`. Each distinct diagnosis
used by that round contributes seven steps, including a diagnosis reused from
an earlier round. Rounds without seven-step results have an empty event array.
For Perfetto, extract the round object, for example with
`jq '.traceEvents[] | select(.round == 1)' diagnosis.trace.json > round-001.trace.json`.
Timestamps mark when the diagnosis was recorded. Use the referenced profiler
artifacts for measured intervals.

The following prompts can help organize `summary.txt`.

```text
Metric and scope (unit, endpoints, useful work, quality):
Observed limiting dependency and competing explanation:
Evidence (artifact, IDs, clock, query, result and missing events):
Conditional upper bound and assumptions:
One change, predicted local signal, target outcome and falsifier:
Observed local/target/output/quality, attribution status and next action:
```

At baseline, write `pending` for an unmeasured outcome. The session records the
summary as text. Use it to explain why a scheduling, caching or parallelism
change should improve the chosen metric. [Integration scope in RFC 131](https://github.com/InferMatrixLab/InferRSI/issues/131)

In an active campaign, use its permitted knowledge route. Reuse the diagnosis
while it applies and record a fresh diagnosis when the limiting dependency changes. Use
[optimization-search-policy](../../planning/optimization-search-policy/SKILL.md)
to rank eligible interventions by expected target benefit, cost and earlier
results. Submit one candidate and hypothesis through `session round`. The
Harness's candidate verdict follows the frozen performance and quality gates.
Report it separately from the mechanism conclusion, including when a candidate
improves the metric but its predicted local signal is absent.
