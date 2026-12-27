# Public benchmark suites

InferRSI can run tasks from a public benchmark suite and score them with that
suite's own grader. Select [OpenRSI-AI-Infra-Bench](#openrsi-ai-infra-bench)
with `--suite openrsi` or omit `--suite` for the default, Φ-Bench.
Use [RSIBench-Infra Lite](#rsibench-infra-lite) for discovery, offline previews,
saved trials and explicitly authorized Codex runs.

## RSIBench-Infra Lite

Use a trusted checkout of the [supported upstream revision](https://github.com/GenSI-THUAIR/RSIBench-Infra/tree/bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f)
outside the InferRSI source and knowledge directories. Run these commands in a
private working directory. Listing needs Git and InferRSI only.

```bash
git -c core.autocrlf=false clone https://github.com/GenSI-THUAIR/RSIBench-Infra.git lite
git -C lite checkout --detach bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f
inferrsi benchmarks external list --suite rsibench-infra --root lite
```

Check `upstream_revision`, `pinned_revision` and `revision_match` alongside the exit code.
An unknown or mismatched revision, dirty checkout or unexpected task set exits
nonzero. The five task records separate declared resources from the Modal
preset's overrides. The Serve allocation alone does not describe the whole job.

### Preview a single task

Prepare the trusted upstream dependencies separately with Python 3.12 or 3.13
and `(cd lite && uv sync --frozen --extra modal)`. The compiler needs Linux,
Bash and permission to create user and network namespaces with `unshare`.
No cloud login, model weights, GPU or API keys are needed. Use a new output
directory each time.

```bash
inferrsi benchmarks external run --suite rsibench-infra --root lite \
  --task infer-qwen3p8-27b --mode oracle --print-config --output preview-oracle
inferrsi benchmarks external run --suite rsibench-infra --root lite \
  --task infer-qwen3p8-27b --mode agent --agent codex --model example/placeholder \
  --print-config --output preview-agent
```

The placeholder model is for checking command construction. Both previews require
`--print-config`. The adapter rejects `selfcheck`, executor options and other
suites' flags. It compiles the upstream preset in a private temporary copy with
an empty home, a minimal environment and no external network. A failed namespace
launch stops the preview. Only selected metadata goes into `<output>/preview.json`
with `formal=false`. The upstream configuration can say `score` even though no
job ran. Keep snapshots, solutions, trajectories and raw output outside knowledge
imports and release packages.

### Inspect an existing trial with Python

Use the revision recorded when the trial was produced. The reader checks the
task in `config.json`, reads the official `verifier/reward.json` and checks the
compressed OCI layer against `artifacts/patch-metadata.json`. It uses the
`steps/optimize/` directories together when Harbor has relocated the step.

```python
from pathlib import Path
from inferrsi.benchmark.external.rsibench_infra import read_result

report = read_result(
    Path("retained-trial"), "infer-qwen3p8-27b",
    upstream_revision="<recorded-suite-revision>", returncode=0,
)
```

Pass the actual process exit code when available. Keep the trial intact for
audit. The reader returns relative file references and retains `diff_id`
separately from the verified compressed digest. An explicit zero can be
`graded` even after a veto. An undefined SOL stays null with the upstream
validity flag and reason. Smoke, calibration or missing compliance evidence
is `ungraded`. Missing or contradictory artifacts yield `invalid_result`.
Process and infrastructure failures take precedence as `runner_failed`.
Offline inspection never authorizes a formal performance claim.

### Authorize one Codex score trial

**Billable**. Follow the [scope and acceptance criteria](https://github.com/InferMatrixLab/InferRSI/issues/1750).
The first acceptance task is `infer-qwen3p8-27b`. The other four tasks use the
same offline checks. Each live request selects exactly one task. The official
source task pins a starting image, a model, frozen data and a baseline. The
agent submits a filesystem layer containing the engine edits and `launch.sh`.
The official verifier applies the layer to a fresh service and runs the checks.

The [upstream running guide](https://github.com/GenSI-THUAIR/RSIBench-Infra/blob/bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f/docs/running.md)
requires an authenticated Modal workspace with permission to prepare model
and data volumes and run the task's sandboxes. Use the task's model revision
and verify the dataset against its `runtimes/open-lite-data.json` manifest.
Agent runs need separate model provider access. Configure the compliance
judge endpoint and credentials through `GRM_JUDGE_BASE_URL` and
`GRM_JUDGE_API_KEY` in the authorized runner. Never pass secrets to the preview.
Use the supported suite environment above and a trusted, built Codex plugin
with its published Knowledge generation and support for `read --task task-performance`.
Preflight exercises that entry in a separate empty home with networking disabled.

1. Record the approver, execution environment, model and judge, permitted egress
   and service exposure, GPU resources, spending limits, timeout, cleanup and retry
   policy on the acceptance issue. Include preparation, storage and provider costs.
   Verify the model and data volumes, baseline and SOL reference. Configure provider
   limits before issuing approval. The default preset allocates one H200 for each
   of Agent, Benchmark and Serve. A local accelerator smoke test cannot replace it.
2. The runner operator supplies a private, one-use approval file via the absolute
   path in `INFERRSI_RSIBENCH_APPROVAL`. Keep the directory outside the checkout,
   writable only by the trusted control account. Use the following non-secret
   fields. Obtain the digest with
   `inferrsi.apps.workflows.rsibench_live.plugin_digest(Path(plugin))`.
   The operator attests that the linked decision and provider limits apply.
   The CLI checks this local record offline. It cannot authorize expenditures,
   verify a GitHub decision or enforce a monetary cap itself.

   ```json
   {
     "decision": "<public-issue-comment-permalink>",
     "task": "infer-qwen3p8-27b",
     "model": "<approved-model-id>",
     "upstream_revision": "<supported-suite-commit>",
     "plugin_sha256": "<approved-plugin-digest>",
     "timeout_sec": "<replace with approved positive integer>",
     "inputs_and_budget_verified": true
   }
   ```

3. Inject `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `OPENAI_API_KEY` and the two
   dedicated judge variables at runtime. Use separate Agent and GRM credentials.
   Optional settings are `OPENAI_BASE_URL`, `REWARDKIT_JUDGE` and
   `GRM_JUDGE_MODEL_METADATA`. Run only on the approved Linux controller.

   ```bash
   inferrsi benchmarks external run --suite rsibench-infra --root lite \
     --task infer-qwen3p8-27b --mode agent --agent codex --model "$AGENT_MODEL" \
     --inferrsi-plugin "$BUILT_PLUGIN" --live --output "$NEW_PRIVATE_OUTPUT"
   ```

`--live` and `--print-config` are mutually exclusive. Omitting both stops before
dispatch. An exclusive `.claimed` marker next to the approval prevents reusing
it. A timeout, interruption or unknown outcome consumes the request. Inspect
`private/job.json`, Harbor logs and the provider console, stop remaining owned
resources and reconcile actual charges before requesting a new approval.
Local process cleanup and a Serve terminal record alone cannot establish full
cloud cleanup. Record cleanup and costs for every attempt on the issue.

### Recheck the evidence

Keep the entire output private. Harbor debug logs may expose environment
values, so the worker disables debug logging and discards raw console output.
The controller writes a selected report in
`result.json`. A zero exit means `trial_checks_passed=true` for one trial.
The link between the call and the submitted change still needs human review.
The control directory contains selected request fields in
`private/request.json`, a compiled suite, the Harbor job, and a separate
`private/receipt.json` and `private/inferrsi/calls.jsonl`. Preserve a trusted
copy of the receipt outside the trial at collection time. Hash comparisons
cannot detect replacement of both the evidence and the trusted receipt.

```python
from pathlib import Path
from inferrsi.benchmark.external.rsibench_trial import summarize

rows = summarize([Path("private-output-a"), Path("private-output-b")])
```

Check `trial_checks_passed` separately from the upstream grade. Before the job
starts, the controller takes `accuracy_rule` from the compiled scoring
configuration after applying the Modal overlay. It retains only `center`,
`tolerance` and `comparison` in the private job record and subsequent receipt.
Only an omitted comparison [defaults to `two_sided`](https://github.com/GenSI-THUAIR/RSIBench-Infra/blob/bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f/verify/inference/infer_verifier.py#L323-L328).
An explicit JSON `null` is invalid. An unusable gate leaves a null rule
without changing dispatch. [Video calibration](https://github.com/GenSI-THUAIR/RSIBench-Infra/blob/bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f/harbor_envs/modal/video_calibration.py#L5-L18)
can change the gate's reference data and source while preserving the rule.

For a graded trial, Benchmark checks that the accuracy in `gate-result.json`,
`benchmark-summary.json` and `reward.json` agrees and is a number in [0, 1].
Keep the original JSON precision. The upstream driver [reads the saved summary](https://github.com/GenSI-THUAIR/RSIBench-Infra/blob/bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f/verify/inference/infer_verifier.py#L1129-L1142)
for scoring. Rounding a displayed value can change a decision at a limit.
Benchmark replays the [pinned verifier](https://github.com/GenSI-THUAIR/RSIBench-Infra/blob/bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f/verify/inference/infer_verifier.py#L239-L245)
using `accuracy >= center - tolerance` for `lower_bound` and
`abs(accuracy - center) <= tolerance` for `two_sided`. A genuine veto can
still yield a verified zero.

On an otherwise complete trial, an older receipt without the rule yields
`missing_accuracy_rule`, an unusable rule yields `invalid_accuracy_rule`,
and a contradictory `accuracy_within_tolerance` yields `accuracy_gate_mismatch`.
Each retains the upstream status, reason and scores with `receipts_verified`
and `trial_checks_passed` both false. Keep the original receipt unchanged.
Today's task files cannot establish which rule was in effect for an older run.

For a receipt with `full_window_sec`, keep the original `performance.window`
inside `verifier/benchmark-summary.json`. The scalar copy in `performance.raw`
omits the counter validity flag and request counts. The
[pinned verifier](https://github.com/GenSI-THUAIR/RSIBench-Infra/blob/bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f/verify/inference/infer_verifier.py#L263-L272)
requires a positive duration of at most 3,600 seconds. The
[window checks](https://github.com/GenSI-THUAIR/RSIBench-Infra/blob/bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f/verify/inference/clean_benchmark.py#L117-L174)
allow one microsecond of absolute error in elapsed time. A clean deadline
can include one partially served request. It counts as attempted. A
completed window must finish every selected request.

The [producer's projection](https://github.com/GenSI-THUAIR/RSIBench-Infra/blob/bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f/verify/inference/clean_benchmark.py#L175-L202)
sets `output_throughput` to the exact quotient of received output tokens
and elapsed seconds. Only the raw `output_tps` comparison uses relative
and absolute tolerances of 1e-9. Replay checks the six request counts,
success rate, prompt limit, arrival mode, request rate and protocol for
internal consistency. The receipt independently pins the duration.

Existing measurement, cleanup and accuracy errors take precedence.
A missing or null embedded window yields `missing_window_evidence`.
An invalid duration, malformed counters or a disagreement with the
projection yields `window_mismatch`. Both leave the grade
and scores visible with both verification flags false. This applies to
older full-window trials too. Separate diagnostic files cannot replace
the embedded record. Trials without a full-duration requirement retain
their existing checks.

Read the original trial on the same filesystem. If you also supply a restored
copy, the [A7 rule](https://github.com/InferMatrixLab/InferRSI/issues/1750)
counts the trial once. The summary checks each distinct resolved directory's
request, controller result and receipt before opening any trial. A failed
controller or unreadable control record keeps its own failure row. Otherwise,
nonblank string `job_id` and `trial_id` values in the receipt identify a trial,
even if its call log is missing. The first occurrence of each pair of IDs
determines its row position.

- Different receipts for one pair yield `conflicting_receipts` before any trial
  files are opened for that pair. JSON key order and whitespace do not matter.
  Preserve the value types when copying receipts. Changing an integer `1` to
  `1.0` or `true` in one copy creates a receipt conflict.
- With matching receipts, the reader checks each copy against its own request
  and evidence. Identical results retain the original row, including a verified
  zero or an ungraded result. If both copies lack the call log, they yield
  one `unreadable_run` row without a score. If one copy passes and the other
  lacks the log, their results differ and the group yields `conflicting_evidence`.
  Each directory costs at most one recheck. The first disagreement ends the group.

Both conflicts return one `invalid_result` with only the IDs, reason, status
and unverified flags. No score survives. Check the original records against
the separately retained receipt before relying on that trial. Rechecking
never dispatches a new job or grants a formal score.

The controller sets `receipts_verified=true` after checking the same trial's
call, submission, deployment and score records. In a later trajectory step,
Codex must use `apply_patch` to add or update an absolute engine path listed in
both the collected changes and the applied layer. A successful patch in the
same step as the read cannot establish ordering. Shell-only edits or an unrelated
patch leave `trial_checks_passed=false` and the raw grade intact.

Even with a matching edit, `optimization_attribution` remains `pending_review`.
Open `call_location.trajectory_file`. Use the zero-based `step_index` and
`tool_index` in `call_location` and `change_location` to compare the guidance
with the edit. Look up `change_location.changed_file_index` in `changed_files`
in `metadata_file` and inspect the actual diff in `layer_file`. Record the call ID, the
recommendation, the bottleneck and the specific change on the acceptance issue.
A successful read followed by an unrelated edit cannot satisfy A3. An agent's
explanation alone cannot establish attribution.

An unchanged `launch.sh` supplied by the task does not count as an engine edit.
The controller hashes the decompressed tar stream without extracting the layer
and applies the size limits from the upstream collector. The verifier must
have applied the same compressed and uncompressed
digests. Only a completed measurement with an explicit accuracy, rollout or
compliance veto can count as a valid zero for this integration. Both reward
and computed SOL must be zero. Missing judge evidence, a service deployment
failure or a shortened run cannot satisfy the acceptance criteria.

Preserve the raw grade even if trial checks fail. The evidence verdict remains
`INCONCLUSIVE` pending human acceptance. Never import raw outputs into Knowledge,
wheel inputs or plugins. Publish only reviewed, redacted evidence. No live
execution is part of default CI.

## Φ-Bench

[Φ-Bench](https://github.com/one2piece2hello/faibench_Frontier_InfraBench)
(arXiv:2609.10226, Apache-2.0): 85 LLM-infrastructure tasks, each a Docker build
context with a starting tree, a grader under `tests/` and reference landings
under `solution/`.

The Φ-Bench adapter keeps four steps separate:

1. **Task package**: read the suite index and one task package.
2. **Change**: land a reference control, a candidate patch or one agent command
   in the task's working tree.
3. **Patch**: capture the working-tree diff with the package's
   `pre_artifacts.sh`.
4. **Independent grading**: run the package's `tests/test.sh` and read the
   `reward.json` it writes.

Benchmark owns steps 1 and 4 (`inferrsi.benchmark.external.phibench`); Apps
owns execution (`inferrsi.apps.workflows.external_benchmark`). InferRSI does not
vendor any task, grader or reference solution. Clone the suite yourself.

## Commands

```bash
git clone https://github.com/one2piece2hello/faibench_Frontier_InfraBench phibench
inferrsi benchmarks external list --root phibench
inferrsi benchmarks external selfcheck --root phibench --task kfc/<name> \
  --executor docker --oracle-tolerance <frozen-tolerance> --output runs/<name>
inferrsi benchmarks external run --root phibench --task kfc/<name> \
  --executor rootless --proot /path/to/proot --mode candidate \
  --candidate-patch candidate.patch --output runs/<name>-candidate
```

`run --mode` takes `noop`, `negative`, `oracle`, `candidate` (with
`--candidate-patch`) or `agent` (with `--agent-command`, a shell command run in
`/app/repo` with `PHI_INSTRUCTION=/app/instruction.md`). Each mode writes
`<output>/<mode>/result.json` with the landing, capture and grading logs, the
captured patch size and the grader's score. `selfcheck` runs the three controls
and writes `<output>/selfcheck.json`; it exits 0 only on `PASS`.

A failed patch capture has status `capture_failed` and `run` exits 1. The
capture and grading logs remain available for diagnosis, but the run exposes no
valid score, even if the grader wrote a reward; its control is `INCONCLUSIVE`.
Capture has its own deadline using the task's verifier timeout budget.

Timed stages use Harness process supervision: a POSIX process group or Windows
Job owns the command and its descendants. Cleanup completes before the next
stage; an execution error or unconfirmed cleanup stops the run with a CLI error.
Each timed stage records stdout in `<stage>.log`, stderr in
`<stage>.stderr.log`, and process/cleanup facts in `<stage>.process.json`.
POSIX descendants that deliberately leave the owned group are outside this
cleanup boundary; process supervision does not provide container isolation.

Timeout values must be finite positive numbers (booleans are not budgets).
An invalid section value falls back to the top-level value; if that is also
invalid or absent, the adapter uses the agent/grader default below. Positive
fractional seconds remain valid.
The rootless executor parses the required budgets before staging or launching
commands, and keeps the same verifier budget for capture and grading.

Agent mode follows the suite's split: `tests/` and `solution/` are **not** in
the agent's step (the suite mounts them only for grading), so an agent cannot read
the hidden cases or the reference patch. proot otherwise shares the host
filesystem, so the rootless executor also covers the suite clone with an empty
directory for the agent step; keep `--python-env`, other copies of the suite and
earlier control runs (they stage `solution/`) outside it or out of reach. The
grading step starts from a fresh `tests/` and an empty `/logs/verifier`. An agent
that exits non-zero or hits its timeout is still graded on the tree it left, as
the suite runner does; `result.json` and the CLI JSON list `agent_timed_out` or
`agent_exited_nonzero` under `warnings`. Exit 0 means a valid grade was obtained,
not that the agent completed successfully; `landing` records that step's outcome.
A grader cut off
at its own timeout adds the hard fail `verifier_timed_out`; that run has status
`verifier_timeout` and `run` exits 1, even when the grader left a reward behind
(the raw score stays in `result.json` for audit), and a control whose grader timed
out is `INCONCLUSIVE`. A grader that leaves no readable reward (`reward.json`, `metrics.json` or `reward.txt`) adds `no_reward_file`; that run has status `no_reward` and `run` exits 1. A grader that exits 124 or 137 counts as timed out too. `task.toml` is read with the same TOML parser as the suite runner, so comments, digit separators and exponents mean the same thing. Without a `timeout_sec` in `task.toml` the steps use the suite runner's defaults (agent 5400 s, grader 3600 s); a reference landing (`oracle`, `negative`, `noop`) is capped at 1800 s, as in the suite runner. `--agent-env NAME` forwards an
environment variable by name into the agent step only (model-provider keys,
`HTTPS_PROXY`, `CODEX_HOME`). The value goes into a mode-600 file inside the
task root (removed after that step), not into the result or the host process
table; the grading step does not inherit it. The agent step is bounded by the
task's own `[agent] timeout_sec` in `task.toml`.

For a batch A/B run over a sample of the suite, see
[one-command Φ-Bench A/B](phibench-one-command.md). It draws tasks in the
suite's type mix, runs plain Codex and Codex + InferRSI per task in an isolated
run directory, and reports the mean reward difference with the quality of the
scored set.

`--inferrsi-plugin DIR` (agent mode, rootless executor) runs the same agent with
InferRSI, using the [Codex plugin](../guides/plugins/codex-plugin.md) the
standard way for a client that cannot import the plugin archive: the built
plugin directory (`tools/plugins/build_codex_plugin.py`, or the unpacked Release ZIP) is
placed at `/opt/inferrsi-plugin`, and a short note appended to
`/app/instruction.md` tells the agent to use InferRSI through that directory's
`SKILL.md` and launcher. Choosing skills and searching knowledge stay with the
agent; nothing is retrieved for it in advance. The original instruction is
restored before grading, `tests/` and `solution/` stay out of the agent's step,
and `result.json` records the plugin's version and `content_sha256` under
`inferrsi`. The task image's interpreter runs the launcher; operations that parse
skill frontmatter need PyYAML there. Without the flag the run is unchanged, so it
is the plain-agent control: keep the task, model, effort, timeout and run count
identical between the two arms.

## Executors

- `docker` delegates to the suite's `scripts/run_task.py`, which builds the
  task image and grades in a fresh offline container. This is the suite's
  reference path. In this slice it runs the reference controls; pass extra
  runner options with `--runner-arg`.
- `rootless` is for hosts without Docker or user namespaces. It recreates the
  image layout in the output directory and maps it onto `/app`, `/opt`,
  `/tests` and `/logs` with [proot](https://proot-me.github.io/). It replays the
  Dockerfile's `COPY`, `ARG` defaults and `ENV`, the one-commit baseline of
  `/app/repo` and the frozen `/opt/verifier-baseline` copies. It does not run
  other `RUN` steps or the image entrypoint (its `/app/timer.sh` budget stub).
  Provide a Python environment with the task's dependencies through
  `--python-env`; otherwise it creates an empty venv, which is enough
  for standard-library tasks. Every result records `fidelity: approximate` and
  lists the Dockerfile steps it did not replay. proot does not enforce the
  read-only `tests/` mount or the offline network that Docker grading uses.

## Control expectations

The self-check follows the suite's own documentation (README "Important
Conventions", `SCORING.md`):

| Control | Landing | Expected |
| --- | --- | --- |
| `noop` | starting tree unchanged | reward 0 |
| `negative` | known-bad `negative.patch` | reward 0 |
| `oracle` | reference `oracle.patch` | implementation task: reward 1.0; performance task: no hard gate, measured speedup equals `ref_speedup` within `--oracle-tolerance` |

Performance tasks use the curve `reward_md_log_speedup_v2_oracle_zero`, which
gives 0 to a submission that ties the anchor. A correct oracle therefore scores
0, and the self-check judges it on its hard gates and measured speedup instead.
Without `--oracle-tolerance` a performance oracle is `INCONCLUSIVE`. Anchors were
calibrated on an NVIDIA H20 or the authors' CPU lane; on other hardware a timed
oracle can miss the anchor and the task needs re-calibration before scoring.
When supplied, the tolerance must be finite and nonnegative; zero requires an
exact match. Invalid tolerances are rejected before any control is run.

## Re-calibrating a timed task on a new host

The grader reads the anchor from the task package's `tests/ref_speedup.txt`
first (`task.toml` `ref_speedup_source`), so a re-calibration is host-local: it
never changes InferRSI. Run the reference landing at least three times on a
quiet GPU, take the median, and write it back into the package:

```bash
for i in 1 2 3; do
  inferrsi benchmarks external run --root phibench --task kfc/<name> \
    --executor rootless --proot proot --python-env <task-venv> \
    --mode oracle --output runs/cal-$i
done
# median of runs/cal-*/oracle/result.json -> score.speedup
printf '5.4874\n' > phibench/tasks/kfc/<name>/task/tests/ref_speedup.txt
inferrsi benchmarks external selfcheck ... --oracle-tolerance 0.03
```

On one NVIDIA L20X (torch 2.7.0+cu126, triton 3.3.0) the H20 anchor 6.4424 for
`kfc/merge-attn-states-combine` measured 5.5196 / 5.4874 / 5.4720 over three
fresh oracle runs (median 5.4874, 0.9% spread); the corresponding self-check
passed with the new anchor at a 3% tolerance (about twice the observed
half-spread). Re-measure per host and per run stack; do not copy these numbers
to another machine.

## Scope of this slice

This entry checks that a suite task, its controls and its grader work on a
host, including one real agent run on a GPU task. The one-command batch tool
runs a task sample and reports the mean reward difference between the two arms;
the [InferRSI benchmark design](https://github.com/InferMatrixLab/InferRSI/issues/665)
(fixed budget, N independent runs, `reach(p)`) is a later slice. The anchor
procedure above calibrates one task on one host, not the whole suite. Φ-Bench's
hidden cases are public, so its results count as a public set only.

## OpenRSI-AI-Infra-Bench

[OpenRSI](https://openrsi.foundation/OpenRSI-AI-Infra-Bench/) evaluates SGLang-Omni
speech pipelines in both streaming and non-streaming modes. Listing requires no
Docker, credentials or GPU. At [suite revision 608da9a](https://github.com/OpenRSI-Foundation/OpenRSI-AI-Infra-Bench/tree/608da9a1b9e41b1d15c25906854f0f350f2abb67)
it discovers five TTS and three ASR packages. Apart from `tasks/README.md`, every entry
under `tasks/` must be a
`*-dual-mode` directory with a `task.toml` declaring `task.name = "rsi/<dirname>"`
and `metadata.tags` containing `sglang-omni` and exactly one of `tts` or `asr`.
An unmatched entry or missing/malformed task yields `Invalid OpenRSI task`.
Discovery also rejects a missing or inconsistent `manifest.json` `task_count`.

```bash
git clone https://github.com/OpenRSI-Foundation/OpenRSI-AI-Infra-Bench openrsi
inferrsi benchmarks external list --suite openrsi --root openrsi
```

Before executing, follow the [upstream running guide](https://github.com/OpenRSI-Foundation/OpenRSI-AI-Infra-Bench/blob/main/docs/running.md)
to verify a trusted checkout, install `rsi-harness` on PATH and prepare a Linux
Docker host with an exclusive GPU. Run from a private working directory; the
harness uses its default `.rsi-harness` data root. Use a fresh output path each time.

```bash
inferrsi benchmarks external selfcheck --suite openrsi --root openrsi \
  --task cosyvoice3-dual-mode --gpus 0 --output runs/cosyvoice-oracle
```

`selfcheck` invokes the upstream `rsi-harness run --agent oracle`; it requires a
completed run with reward 1.0. It writes the combined report to
`<output>/selfcheck.json` as well as the per-mode `oracle/result.json`. This checks
the evaluator, not a speedup. For other GPU types recalibrate the H100 baseline as
upstream specifies and export `RSI_BASELINE_JSON` for the selected task. The Oracle
assesses only whether the reference package obtains reward 1.0. When running
`run --mode oracle`, reward 1.0 exits 0 and any other graded reward is `FAIL`
(exit 1); an ungraded result is `INCONCLUSIVE` (exit 1). Configure agent credentials with the
harness, not command-line secrets. The following starts a potentially billable
agent run with the task's full time budget:

```bash
inferrsi benchmarks external run --suite openrsi --root openrsi \
  --task qwen3-asr-1.7b-dual-mode --gpus 0 --mode agent \
  --agent codex --model "$MODEL_ID" --agent-auth local --output runs/asr-agent
```

RSI-Harness owns container isolation, submissions, gates and scoring. InferRSI
writes `<output>/<mode>/result.json` with the run ID, best score and round, and
path to the harness summary relative to the mode directory. Inspect the private
`logs/runs/` tree there for per-round reports. Exactly one run directory is
required in each fresh output tree; additional directories invalidate the result.
A completed run retains `timed_out` and a warning if its agent budget expired.
The summary also records the selected GPU and model. A completed agent score of
zero is graded; missing or invalid results and runner errors exit nonzero.
The score is the harness result and carries no separate 24-hour leaderboard audit
or InferRSI campaign verdict. `--reasoning-effort` is passed to the chosen agent;
`--agent-auth local` selects its host CLI login. Other credential sources use
the harness's environment configuration. `--executor docker` is the only accepted
executor for this suite, with isolation delegated to RSI-Harness. Φ-Bench patch,
rootless and plugin options do not apply. Upstream submission and telemetry behavior
has not been independently verified; the adapter makes no separate leaderboard upload.

The adapter's command flags and `final_result.json` schema are based on
[OpenRSI-Index revision 1223c5f3](https://github.com/OpenRSI-Foundation/OpenRSI-Index/tree/1223c5f3542bc56bf853547a026d1b85e56bcb42/RSI-Harness).
The adapter reads the completed run's agent, score, round, total rounds and
`timed_out` fields.
