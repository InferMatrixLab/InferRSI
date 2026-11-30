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
        "Trace backwards from the metric endpoint, or downstream from a sustained queue. Identify the prerequisite that delays progress.",
        "Attach an artifact locator and replayable extraction. Keep local signal, outcome and candidate selection separate."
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
      "limitations": [
        "A trace overlap is descriptive. Confirm a mechanism under the target workload before crediting an end-to-end gain."
      ]
    }
---

# Diagnose an inference bottleneck

A bottleneck limits a named metric under specific workload, output, quality and
resource conditions. At baseline, produce a candidate explanation and the
observation that would disprove it. Revisit it after a controlled round.

## Follow the metric to the limiting dependency

1. **Anchor the measurement.** Record the workload, hardware, concurrency or
   arrival rate, useful output, quality, metric direction, unit, aggregation and
   clock endpoints. Use the campaign's frozen gate, budget and known noise.
2. **Choose the trace cut that answers the question.**
   - For latency, trace back from the user-visible endpoint. For a percentile,
     inspect requests around the target quantile and their actual dependencies.
     For a batch, follow the last completion that controls the benchmark stop,
     including earlier requests that had to release an admission slot.
   - For steady-state throughput, compare arrival and completion rates for the
     same units over a sustained load window. Locate accumulating work or full
     buffers and follow backpressure downstream until the blocked consumer's own
     dependency is identified. A short burst or a starved input calls for a
     different window or an input-supply hypothesis.
   - For a ratio such as batch RTF, report the numerator and denominator for
     each run. Fixed-output wall time can isolate the numerator's contribution
     when generated output lengths differ.
3. **Check observability on this path.** Join request, chunk and device events
   using recorded identities and a common clock or explicit clock anchors.
   Check that the specific endpoints and predecessor events exist. Global
   event coverage alone cannot establish coverage at the tail. If a join,
   clock or endpoint is missing, report the known subtotal and the smallest
   missing observation that would distinguish the remaining causes. Two valid
   benchmark elapsed times can still be compared when a missing cross-clock
   anchor prevents attributing their difference to the device.

For each gap, ask which input, queue slot, producer, launch or device completion
had to arrive last before work could advance. Carry that dependency forward
to the objective endpoint. Save the artifact and event IDs, time window and
replayable extraction with the resulting duration or rate. A top-k ranking or
overlap can suggest where to look. The dependency explains why a delay matters.

## Bound the effect and design one control

Merge overlapping intervals in the same clock and scope before assigning
elapsed time. A real-time input pace or an admission limit can bound batch
completion even if the accelerator is idle. Keep the combined bound separate
from the time attributable to one stage. Use
[performance-ceiling-analysis](../performance-ceiling-analysis/SKILL.md)
to compare plausible removable time or capacity against the target gap.
For a CUDA host-preparation hypothesis, map the actual worker markers and
measurement window before calculating host work exposed during device gaps.
[Trace evidence and worked controls](references/trace-evidence.md) includes
an executable overlap query, its scope and the upstream methods.

Predict both a local observation and the metric outcome, name a competing
explanation, and select one in-scope change that separates them. Compare on
the same input, load, resource, output and quality contract. A diagnostic
bypass that changes the delivered work establishes at most a conditional bound.
Use the agreed number of trials. If a small difference cannot be distinguished
from known or uncharacterized variation, record that uncertainty.

## Record the conclusion and choose the next search

| Evidence in this workload | Attribution and next action |
|---|---|
| Only a baseline hotspot or coincident intervals | Candidate hypothesis. Record the competing cause and a discriminating observation. |
| The intervention changes the expected local signal and the end-to-end metric as predicted, clears the agreed gate, and preserves work and quality | Verified for this metric and load. To call it the *primary* limit, compare exposed contribution with plausible alternatives. If search continues on an adopted candidate, check the new limiting path. |
| The local mechanism changes as predicted, with comparable work and quality, but the target shows no demonstrated gain | This round did not support the proposed end-to-end attribution. Lower this candidate's priority under these conditions and inspect overlap, other queues or the next dependency. Distinguish a noisy small delta from a measured regression. |
| The local intervention missed its target, the endpoint or clock is missing, work differs, or the measurements cannot discriminate between predictions | Insufficient evidence. Name the missing marker, comparison or signal. Use the frozen campaign policy to determine candidate retention separately. |

Use this compact UTF-8 summary for `inferrsi session diagnose --directory
<campaign-dir> --bottleneck '<scoped hypothesis>' --evidence <summary.txt>`:

```text
Metric and scope (unit, endpoints, useful work, quality):
Observed limiting dependency and competing explanation:
Evidence (artifact, IDs, clock, query, result and missing events):
Conditional upper bound and assumptions:
One change, predicted local signal, target outcome and falsifier:
Observed local/target/output/quality, attribution status and next action:
```

At baseline mark unmeasured predictions as pending. In an active campaign use
its permitted knowledge route, reuse the diagnosis while it applies and record
a fresh diagnosis when the limiting dependency changes. Use
[optimization-search-policy](../../planning/optimization-search-policy/SKILL.md)
to rank eligible interventions by expected target benefit, cost and earlier
results. Submit one candidate and hypothesis through `session round`. The
Harness's candidate verdict follows the frozen performance and quality gates.
Report it separately from the mechanism conclusion, including when a candidate
improves the metric but its predicted local signal is absent.
