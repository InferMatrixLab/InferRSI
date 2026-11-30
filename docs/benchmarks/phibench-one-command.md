# One-command Φ-Bench A/B run

`tools/phibench_ab.py` draws a task sample, runs plain Codex (control) and
Codex + InferRSI (experiment) on every drawn task, and prints one score. It
builds on the single-task adapter in [public benchmarks](public-benchmarks.md)
and adds the batch layer: sample, isolation, retries, partial-run reporting and
score quality.

The score is the experiment arm's mean reward minus the control arm's mean
reward over tasks where both arms produced a graded reward. A positive number
means the InferRSI arm scored higher. The tool also prints wins/losses/ties,
token use, and how many scored tasks had a passing selfcheck, no host
calibration, an empty patch or a timeout.

## Prerequisites

- A local Φ-Bench clone (`tasks_index.json` at its root).
- A prepared task Python environment, or one per task through `--taskenv`.
- `proot`; the A/B run uses the `rootless` executor. Docker is not supported here because
  the InferRSI plugin arm requires the rootless executor.
- The Codex CLI and a built InferRSI Codex plugin directory.
- The model-provider variables the agent needs (`OPENAI_API_KEY`, `CODEX_HOME`,
  `HTTPS_PROXY`, ...); name them with `--agent-env`.

The tool runs the same per-task sequence as the host script: probe, three
oracle calibrations, selfcheck, control arm, then experiment arm. Calibration
replaces the H20 anchor in a private task-package snapshot with the host median.
The source clone is not modified. The snapshot persists under the task's run
directory and is reused on resume; separate runs have separate anchors.

## Quick start

```bash
# All 84 runnable tasks: four GPU workers and two CPU workers.
python3 tools/phibench_ab.py \
  --root phibench --out ab-20261128 \
  --plugin /path/to/inferrsi-codex-plugin \
  --venv /path/to/task-venv \
  --agent-command 'codex exec --cd /app/repo ...' \
  --agent-env OPENAI_API_KEY --agent-env CODEX_HOME \
  --gpu-prefix 'gpu run --gpus 1 --timeout 8h --note phibench --' \
  --cpu-prefix 'taskset -c 160-167'
```

Twenty tasks with the suite's type mix:

```bash
python3 tools/phibench_ab.py --n 20 --seed 1 ...same options...
```

Resume a stopped run (only unfinished tasks or failed arms with attempts left
are retried). The saved run remembers the plan and the worker options, so
`--out` is enough; passing `--n`, `--seed` or another plugin is rejected because
it would mix two plans:

```bash
python3 tools/phibench_ab.py --resume --out ab-20261128
```

Score an existing run without running anything; the saved run also remembers
the suite root:

```bash
python3 tools/phibench_ab.py --score-only --out ab-20261128
```

## Isolation and reuse

Each run owns `<out>/runs/`. A task's `summary.json` records the run id, the
plan hash (selected task metadata, task-index digest, `--n`, `--seed`, plugin
hash, agent command and CLI)
and the plugin hash. The orchestrator reuses a summary only when all three
match and the task is finished. A second `--out` with different `--n`, seed or
plugin is refused instead of silently mixing old results; `--resume` verifies
the same identity, including changes to a task's device, package or reward
metadata even when its name is unchanged. Legacy plans without the current
task-index/taskenv identity fields cannot resume; start a new `--out`. Score-only
uses the saved task metadata when available. This is the fix for the earlier failure where `--n 20
--seed 1` found 20 finished tasks and scored their old summaries without
running anything.

`--out` is required to be new, or to belong to the same run and be used with
`--resume` or `--score-only`; the tool does not overwrite an unrelated
directory. It prints how many tasks were newly run, reused and left unfinished.

The plan also hashes the contents of `--taskenv`. Editing that file refuses
resume before any worker launches, and each worker verifies the planned digest
before reading it. Explicit options that differ from the saved plan are refused,
including executor, oracle tolerance, retry limits and explicit default values.
Each summary records the digests of the actual reference anchor and verifier
manifest used for grading. Unexpected edits to those saved anchors block resume.

Calibration saves a durable pending marker before writing either anchor. Its
result and the updated anchor digests commit together in one summary replace.
An interrupted update blocks resume and scoring; use a fresh output directory.
Existing snapshots without an anchor receipt also refuse resume.

Keep the base `--venv` and `--pythonpath` source checkout unchanged throughout a
run and its resumes. Their contents are not hashed. Changing dependencies or
the source checkout requires a fresh output directory with the new environment.
Step copies provide write isolation; they do not freeze these external inputs.

For `--no-calibration`, available numeric source anchors are compared with the
task-index reference value. A mismatch stops the task. Missing/unsupported
reference metadata is recorded as unknown and counted as an unverified source
anchor in score quality; the actual file digests remain in the summary.
Each source is parsed independently. A known finite conflict stops the task
even when another source is malformed or non-finite; unknown never masks it.

A probe must exit successfully before calibration or either arm, including when
reusing a saved probe. Missing results, timeouts and nonzero exits stop the task
and exclude its rewards from scoring. On Linux, timeout cleanup retains each
descendant's PID and start time before sending SIGTERM, then kills survivors
even if the CLI has exited or a child created its own session. Group cleanup
includes later forks in the tracked groups. A cleanup failure preserves the
step environment, blocks subsequent attempts and excludes the task from scoring;
inspect surviving processes before starting another run. Environment/bind copy
failures are recorded in the step summary.

## Exit status

`0` means every selected task produced a graded reward for both arms. `2` means
at least one task is unfinished, failed or unscored (the run is still written;
use `--score-only` later). `--allow-partial` makes a partial run exit `0` after
printing the missing tasks.

## Score quality

The raw mean difference is sensitive to which tasks are included. The output
therefore reports, over the selected tasks:

- selfcheck `PASS` / `FAIL` / `INCONCLUSIVE` / missing;
- tasks with no host calibration (`ref_l20` is missing);
- uncalibrated tasks whose source anchor could not be checked against the index;
- tasks where at least one arm captured an empty patch;
- tasks where an arm timed out;
- tasks whose probe exposed `tests/` or `solution/` to the agent (the task
  stops before the arms and is excluded from the score, not silently scored;
  start a new run after fixing the staging).

It also prints the score after excluding each of those groups, so a
small difference is not presented as a stable effect when the
inclusion rule changes its sign. The same facts are in `score.json`; per-task
rows are in `compare.json`.

## Validation on the 78-task snapshot

The reproduction below predates strict probe-result validation. Historical
summaries without a successful probe record are now excluded from scoring.

The 2026-11-27 snapshot (78 tasks with both arms graded) was re-scored with
this module's scoring code. It reproduces the earlier numbers: score
`-0.008486`, control mean `0.106637`, experiment mean `0.098151`. The scored
set contains `40` selfcheck `PASS`, `35` `FAIL`, `3` `INCONCLUSIVE`, `28` tasks
without host calibration and `9` with at least one empty patch. Excluding those
groups gives `+0.001614`, `-0.023792` and `-0.009593` respectively, which is why
the raw mean difference is printed next to its sensitivity rather than alone.

## Host-specific execution

- `--cli` is the command that runs the InferRSI CLI (default:
  `python -m inferrsi`). A source checkout can use
  `--cli 'python phi-cli.py' --pythonpath src`.
- `--taskenv` is a JSON object keyed by task id. Each entry may set `venv`,
  `overlay`, `replace`, `binds`, `copybinds` and `deepcopy`; these are the host
  stand-ins the rootless executor needs when a task image would build models,
  datasets or a task venv.
- `--gpu-prefix` and `--cpu-prefix` wrap each task's worker, for example a GPU
  reservation command or a `taskset` line. `{task}` and `{out}` are expanded.
- `--gpu-workers` and `--cpu-workers` set how many tasks run at once in each
  pool; both are saved with the run and restored by `--resume`.
- `--executor` is fixed to `rootless` for a run; the entry point rejects
  `docker` before starting any task instead of failing after probe/selfcheck.

## Scope

One run per task per arm, fixed arm order (control first), rootless replay when
Docker is unavailable. It does not implement the InferRSI benchmark design's
`reach(p)` or N independent repetitions; it executes the suite's tasks and
scores the two arms with the suite's grader. The suite's hidden cases are
public, so results count as a public set only.
