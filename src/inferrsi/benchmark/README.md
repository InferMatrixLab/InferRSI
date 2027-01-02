# Benchmark

Benchmark owns task definitions, resource preparation, measurement rules,
and independent assessment. Apps assembles task execution with Harness and
delivers Knowledge context where the workflow calls for it.

## Entry points

- [`registry.py`](registry.py) discovers and describes packaged tasks without
  loading their execution runtimes. Use `inferrsi benchmarks list`,
  `show <name>`, and `run <name> ...` through the Apps CLI.
- [`preparation.py`](preparation.py) exposes `PreparationService` to validate a
  frozen protocol and pin its resources. [`assessment.py`](assessment.py)
  exposes `AssessmentService` to assess fixed retained evidence offline.
- [`evaluation.compare`](evaluation/comparison.py) compares [independent or
  paired system rounds](#compare-assessed-system-rounds) from a frozen plan
  and previously assessed results.
- [`external/`](external/) reads [Φ-Bench](external/phibench.py) and
  [OpenRSI](external/openrsi.py) task packages and judges their graders' output;
  Apps runs them with `inferrsi benchmarks external`. For
  [RSIBench-Infra Lite](external/rsibench_infra.py), Apps only lists tasks and
  previews configurations. The Python reader checks existing trial files offline.
  See [public benchmarks](../../../docs/benchmarks/public-benchmarks.md).
- [`paired_agent/`](paired_agent/) checks [offline paired comparisons](../../../docs/benchmarks/paired-agent-protocol.md)
  of native tools and optional knowledge lookup. It accepts recorded observations only.
- [`metrics.py`](metrics.py) reads and validates trial metrics. Task packages
  supply their own workload semantics and correctness rules.
- [`validators/ranking.py`](validators/ranking.py) compares top-K recommendation lists
  on fully run test splits with a frozen reference. The campaign plan gives each split
  one gating metric and a relative loss bound, and no split may lose more than its bound.
  The verdict uses the measured scores only. The report's `quality_passed` is `true`,
  `false`, or `null` when evidence is missing or invalid.
- [`video_quality.py`](video_quality.py) and
  [`video_quality_sequential.py`](video_quality_sequential.py) execute fixed-target
  VBench recipes through an injected Harness launcher. The
  [video quality guide](../../../docs/guides/video-quality.md) covers full-result
  replay, bounded count adapters and generation-saving statistical stopping.
  [`confidence_sequence.py`](confidence_sequence.py) owns the pure finite-population
  statistical engine; Harness owns persistent whole-session risk accounting.
  [`video_quality_qualification.py`](video_quality_qualification.py) checks scoped
  scoring against retained complete baseline results before statistical admission.
- [`indexer_comparison.py`](indexer_comparison.py) holds pure CPU comparison
  and descriptive scoring rules for two Indexer `RankingPolicy` arms over
  normalized retrieval/delivery facts (`inferrsi benchmarks indexer-compare`).
- [`analyzer_comparison.py`](analyzer_comparison.py) holds pure CPU comparison
  and descriptive scoring rules for two paired Analyzer `AnalysisPolicy` arms
  over normalized `compare_manifest` replay facts
  (`inferrsi benchmarks analyzer-compare`).
- [`analyzer_evolution.py`](analyzer_evolution.py) holds pure CPU evolution
  rules (disjoint dev/held-out suite validation, proposal envelope verification,
  development selection, mandatory rerun agreement, deterministic coordinate
  control, and single-use held-out gate) for P2 Analyzer rule iteration
  (`inferrsi benchmarks analyzer-evolve`).

## Compare assessed system rounds

Pass the decoded plan and the concatenated rows from the two arms to
`inferrsi.benchmark.evaluation.compare`. The first arm is the treatment.
The evaluator must bind `plan_id` to one immutable design, verify the rounds
and provide independent final measurements. The function does no I/O.
Existing `benchmarks compare` reports and candidate-only results use different
schemas and cannot serve as round assessments.

```python
from inferrsi.benchmark.evaluation import compare

plan = {
    "schema": "evaluation-plan-v1", "plan_id": "demo", "arms": ["new", "old"],
    "tasks": [{"task_ref": "speech", "repeats": 3, "target": 2,
               "protected_tolerance": 0.1}],
    "minimum_samples": 3, "tolerance": 0.05,
}
rows = [
    {"schema": "evaluation-round-v1", "plan_id": "demo", "task_ref": "speech",
     "arm": arm, "repeat": i, "execution_id": f"{arm}-{i}",
     "conditions_verified": True, "selection": "sealed", "quality": "passed",
     "budget": "within", "disqualified": False, "benefit": benefit}
    for arm, values in [("new", (2, 3, 200)), ("old", (1, 100, 100))]
    for i, benefit in enumerate(values, 1)
]
report = compare(plan, rows)
assert report["benefit_ratio"] == 0.03
assert report["protected_regressions"] == ["speech"]
assert report["tasks"][0]["attainment"]["rates"]["new"] == [1, 1]
```

Freeze the method before collecting results. Independent repeats (default)
use the ratio of arm medians. For `method="paired"`, each task also declares
`pair_keys`, e.g. `{"new": ["a", "b", "c"], "old": ["c", "a", "b"]}` in
one-based repeat order. Each key identifies the same workload, seed and
device conditions in both arms. Each assessment supplies the **observed**
`pair_key`. The paired estimator takes the median of ratios matched by key.
Both designs use a geometric middle for even samples. A mismatched key
leaves the planned pair incomplete. No other position can fill it.

| Assessed fact | Meaning |
| --- | --- |
| `execution_id`, `conditions_verified` | Unique execution and confirmation of actual conditions throughout the round. Missing evidence excludes that position from the benefit comparison. |
| `selection` | `sealed` for a verified on-time choice, `no_final` for a normal seal without a choice, `unknown` if selection or material feedback is unresolved. |
| `quality`, `benefit` | `passed`, `failed` or `unknown`. Supply a positive verified gain factor (candidate/baseline throughput or baseline/candidate latency) or null. |
| `budget`, `disqualified` | `within`, `over` or `unknown` for the whole round, including failed attempts. Set `disqualified` only for a confirmed violation invalidating this round. |

The result preserves all planned positions. Identical deliveries count once.
Conflicting records, reused executions and foreign plans raise `ValueError`.
Only complete coverage supplies a task `value`. A subset can supply
`observed` only. The overall ratio is the equal-weight geometric mean across
tasks and stays null if any task is incomplete. It uses the exact product
of the squared task ratios before rounding the final root. Two tasks with
benefits of 10 versus 1 and 1 versus 10 therefore tie at zero tolerance.

The optional `target` is an inclusive minimum benefit. Over-budget and
disqualified rounds are invalid. Unresolved selection gives an unknown
outcome. No final, failed quality and confirmed target misses count as
misses. A hit requires verified budget compliance. Each rate spans met
to met plus unknown, divided by planned rounds. The difference bounds
subtract the opposite reference endpoints. These are missing-data bounds.

The minimum applies per arm or to matched pairs. Once that minimum is met,
a complete task ratio below `1 / (1 + protected_tolerance)` establishes
a protected regression even if billing is incomplete.
`same_budget_direction` additionally requires verified budgets. It is
1 above `1 + tolerance`, −1 below its reciprocal and 0 inside the inclusive
band. An established protected regression withholds the overall direction.
These descriptive comparisons cannot establish held-out independence,
statistical significance or a change to default recommendations.

## Compare Seed-TTS streaming results

Use the detailed JSON from `vllm bench serve --omni --save-result --save-detailed`.
Run separate quality passes with per-utterance WER and SIM enabled. Use numeric
gates from the governing acceptance issue. For example:

```sh
python -m inferrsi.benchmark.validators.seed_tts \
  --manifest "$manifest" --locale "$locale" --count "$count" --concurrency "$concurrency" \
  --baseline base-1.json base-2.json --baseline-quality base-quality.json \
  --candidate opt-1.json opt-2.json --candidate-quality opt-quality.json \
  --min-reduction "$reduction" --max-wer "$wer" --min-sim "$sim"
```

For forward and reverse service orders, list each arm's timings by the same
logical visit. With two timings per visit, pass `--timing-block-size 2` to
report both visit means and require the RTF gate in each visit as well as in
the pooled result. The block size is the number of timings per visit. A block
spanning all repetitions tests only the pooled mean.

Each arm's separate quality run can use serial requests or a different request
rate. It must identify the same backend, endpoint, model and tokenizer and
supply complete WER and similarity results. It can omit packet timings and
request intervals. The timing files must include both, and the final packet
must arrive by the end of its request, allowing one microsecond for rounding.

The comparison recomputes interval overlap and averages per-request RTFs from
the last audio packet and the received PCM frame count. Quality rows must cover the ordered manifest. Timing-only client JSON
omits utterance IDs, so record the dataset hash, ordering, command, server
revision, deployment hash and scorer versions alongside the runs. Exit codes
are 0 for observed gates met, 1 for a missed gate and 2 for invalid evidence.
A campaign verdict also requires the issue-scoped plan and provenance.

## Add an engineering task

1. Create a package under [`tasks/`](tasks/) with `task.json`, `TASK.md`, and
   `benchmark.py`. Keep the baseline, inputs or input requirements, checks, and
   license with the package. Include task qualification and integration tests.
2. Add the directory name to `packages` in [`tasks/index.json`](tasks/index.json).
   Schema version 1 requires unique lowercase alphanumeric names separated by
   hyphens. The common list, show, and run commands discover it through the registry.
3. For an iterative task, supply the task's `optimization.py`. Discovery for
   `list --iterative` checks file presence without importing task code or
   probing devices.

The [Apps launcher](../../../docs/guides/apps.md#benchmark-launcher) forwards the task's
arguments and returns its exit status. Tasks own device setup, timing, and
correctness. The MoE entry passes the injected `execute_trial` callback to
its evaluation code, then supplies its metric reader and metric key to the
executor.

See the [engineering workloads](../../../docs/benchmarks/engineering-benchmarks.md)
and [iterative workflow](../../../docs/benchmarks/optimization-benchmarks.md). The
[registry, launcher, and engineering task tests](../../../tests/benchmark/test_benchmark_operations.py)
and [assessment tests](../../../tests/benchmark/test_benchmark_assessment.py) cover these seams.
