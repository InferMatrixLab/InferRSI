---
name: inferrsi
description: Use InferRSI to look up inference mechanisms, facts and sources, or to carry out inference Tasks such as day-zero model support, performance optimization, debugging, accuracy repair, version alignment and runtime development.
---

# InferRSI in WorkSwarm

## Look up knowledge

For a managed campaign, use the [session CLI](#run-managed-rounds) instead
of standalone tools. Outside a campaign, call `inferrsi_find` with the
engine and feature or symptom. Use
`query` alone for Skills and Cases. Scoped Records require `purpose`; pass
`conditions` as an object, not just words in the query.

- For how something works, use `purpose: "mechanism"`. Include the backend
  of the implementation you are explaining. For a general question you can
  choose a concrete example, such as `conditions: {"backend":"cuda"}` for a
  CUDA implementation. Identify it as an example, not the user's environment.
- For a specific deployment, use only established facts. Ask for a missing
  fact if it determines applicability. Never switch backends to obtain a hit.
  Use `purpose: "action"` before recommending a change.

If the results are unrelated or empty, check the scope before rephrasing.
Do not loop over synonyms. Call `inferrsi_read` with the exact `read.target`
from a relevant hit. Continue a partial read with `next_read.target` as needed.
Cite the opened material and its source. If it does not answer the question,
say what is missing; a navigation entry alone is not evidence of a mechanism.

## Launch the CLI for a Task or setup

Open this Skill with the host reader when only its discovery description is
visible. Call `inferrsi_runtime_info({})` and require `success`. Use its absolute
`launcher` path and the user's target workspace as cwd. Run
`python -X utf8 "<launcher>" <args>` or `python3 -X utf8 "<launcher>" <args>`,
whichever runs Python 3.10+ on the host. For setup, check `--plugin-info` and
`--help` and report readiness for the intended workspace.
Repair the installed plugin or interpreter if missing. Core knowledge needs
no separate pip install. Setup and lookups require no benchmark or device probe.

## Check a task without starting it

For "only check this task" or a `task.preview` request, use the
[read-only preview procedure](references/task-preview.md). After
`inferrsi_runtime_info({})`, use the returned launcher with the backend executor
and the same interpreter for `plugin capabilities --json` and
`task preview <authorized-file> --json`. The file and cwd must be readable by
that backend. The locator only discovers paths; its success is not a preview.
Return `errors`, `blockers` and `sources` without filling missing requirements
or starting a session.

## Load the primary inference task

Use this workflow when the user asks you to carry out an inference Task with
a deliverable below. Choose a row by the requested acceptance result and
**read its `instructions` before the first Task evidence search**.
If it fails, stop and report which Task is unavailable.

| Requested deliverable | Task entry command |
| --- | --- |
| Support a new model on day zero | `read --task task-day-0` |
| Meet a performance target on a working baseline | `read --task task-performance` |
| Diagnose a crash, hang or execution failure | `read --task task-debug` |
| Repair an accuracy or output-quality regression | `read --task task-accuracy` |
| Align engine, framework or plugin versions | `read --task task-version-alignment` |
| Build a fork retaining the parent engine's execution core | `read --task task-derived-engine` |
| Bring up an independently owned runtime on a target device and OS | `read --task task-independent-engine` |

Use the actual target stack, workload and gates. Load supporting material
only when the Task calls for it. Frozen evaluations use their assigned Task and
knowledge condition, including knowledge-off isolation. Setup, dashboard and
explicit evidence-ID requests use their own commands.

## Optimize an ordinary user project

Use the current chat. After entering `task-performance`, run
`task intake evaluate --task task-performance --record <record.json> --json`
for a fresh record before building, profiling, measuring or setting gates.
Use `--source prompt` only for supplied values, `--source repo_inspection`
for observed facts and `--frozen <user-selected-file>` for a user-selected plan.
If `needs_user_input` is true, ask the first related batch in WorkSwarm and
wait for actual replies. Record them with
`task intake answer --record <record.json> --question <id> --value <value>`
or `--unknown`, then re-evaluate. Confirm numeric performance and quality
targets with direction, bounds or tolerance and units, plus baseline, workload,
concurrency, benchmark versions and splits, profiling and budget.

Use `session start project --help`. Put output outside the editable project,
declare all inputs with `--include` and freeze scripts and inputs with `--protocol`.
Checks use the retained `{candidate}`, `{baseline}`, `{protocol}` and `{result}`
paths as applicable. For AB/BA set `--quality-benchmark` and have the quality
script report the approved `dataset`. Include `unit` on numeric scores.

Before freezing any project performance goal, apply the performance-ceiling-analysis
procedure to evaluate the proposed target against comparable baseline variation
and calibrated end-to-end headroom. Preserve the source of each target. Pass the
calibration and rationale to `session start project --target-review <file>`; the Harness
computes the feasibility decision before freezing. Revisit unsupported goals or
collect missing evidence without silently relaxing a user requirement.

Run `session start project --prepare-intake --intake <record.json>` with the
actual options and resolve mismatches. At `brief_review: awaiting_confirmation`
show the complete `task_brief.conditions` and `campaign_launch`. Ask separately
in WorkSwarm for explicit approval of that brief even when the request was
complete. Wait for the reply. Answer its `q:task_brief:...` with `approve` or
`revise`. Prepare a revised brief for fresh approval. Keep preparation read-only
until approval. Start with `session start project --intake <record.json>` using
the same record and options.

## Run managed rounds

Edit the working candidate, submit each hypothesis with `session round`, read
feedback and keep failed rounds. Only when knowledge is permitted, use
`find "<question>" --session <dir>` for ordinary projects and benchmarks,
then follow the selected hit's `read_args`. For a service, follow the
[service rules](#service-sessions) below.
For AB/BA and benchmark rounds pass a used read's `reference.path` to
`--knowledge-ref`.

### Service sessions

Check the frozen plan. With `knowledge_allowed: false` or `knowledge-off`,
skip retrieval and lookup suggestions. Otherwise keep `--session`.
Check the current status (inside
`receipt` if wrapped). For a per-attempt service
(`evaluation_mode=service_reuse`), use these rules throughout the campaign.
They override other search instructions in Tasks, Skills and
`recommended_find_args`. Preserve stall evidence. Service Find cannot return
historical Cases. If a Case is needed, report that limit and use
current evidence.

Use `native_preflight.status` only if already verified for the same launcher
and active knowledge source. If unsure, report the gap and skip retrieval.
Do not probe, infer the library from session mode or errors, or switch tools.

- `guide_ready` (sealed). For a permitted Record question, pass known facts
  as a JSON object. For a change use
  `find "<question>" --session <dir> --kinds record --purpose action --conditions <known.json> --no-external --json`.
  For an explanation use
  `find "<question>" --session <dir> --kinds record --purpose mechanism --conditions <known.json> --no-external --json`.
- `source_guide_ready` (unsealed). Omit `--purpose`. Use
  `find "<question>" --session <dir> --kinds skill --no-external --json`
  or `--kinds record` if the catalog provides Records.

Check the returned kind. Run the selected hit's exact `read_args` through the
same launcher. Verify delivery and applicability. An empty result says
nothing about past Cases.

### Record use and finish the campaign

With a per-attempt service instance, InferRSI retains prepared contexts
automatically. Citations are optional. To cite a local Read, pass its
`reference.path` with `--knowledge-ref`. The Read must match this session
and the current reference epoch. In staged campaigns, it must also match
the current evaluation stage. Find, external and stale receipts do not
qualify. Each attempt records its own citations. To reuse a valid receipt
on a retry, pass its path again with `--knowledge-ref`.

When a passage influences a choice, describe it in the hypothesis and append
`[use REF | EXACT SOURCE EXCERPT]` with its material ref and a verbatim excerpt
on one line.

When the host supplies a Codex rollout, record its starting line in a separate
tool call before searching. Run each Find and emitted `read_args` separately
with complete output. At round end, `evidence import-search` uses the inclusive
line range, corpus root and `--archive-review`. For capture receipts with
`sha256`, supply each Find and Read `--context-id` from
`reference.path` (`knowledge/<id>.json`). Retrieve a clipped completed receipt
in its own call with `session status --session <dir> --round-receipt <round>`
before import.

Use `up_to` for a limit or `exact` for fixed rounds. Reserve time for independent
`session final`. For early stop, supply `--reason <why>` to retest the retained
best candidate. `session recover` only collects existing work. Keep managed
receipts in the session. Import observed usage and leave missing values unknown.
Report the project result, then follow [Offer trace feedback](#offer-trace-feedback).

## Complete an optimization task benchmark

Default to a fresh WorkSwarm chat unless the user selects the current one. Use
`benchmarks list/show` and `agents prepare --prompt-file ...` with the task and
runtime revisions, entry Skill, launcher, knowledge condition, budgets,
sampling, environment and output paths. Give a self-contained prompt free of
prior solutions and history. With `agents dispatch`, `may_create: true` permits
one native creation call with the exact returned prompt in the selected
workspace and host/model. Use `agents bind` for the confirmed native ID and
creation receipt. Monitor through the host's tools, cancel there if needed, then
use `agents record` for actual observations and deliverables. If creation is
unavailable or uncertain, report it and verify any existing session before
proceeding. The execution chat performs the task itself.

In that chat, use `session start benchmark` with the frozen controls and read
the returned `TASK.md`. If the benchmark requires a frozen Find request and card,
complete that delivery before the first round. Use the managed round procedure
above, complete the frozen budget and run `session final`. Report `summary.json`,
round data and observed usage. Then follow [Offer trace feedback](#offer-trace-feedback).

## Offer trace feedback

In the interactive reporting chat, after giving the user the final result of
a native project or benchmark optimization, ask once per run in their language,
even on failure or an interrupted run that has ended. Use a native question card
when available. Do not include trace data in the question.

> Would you like to share a redacted trace of this run with InferMatrixLab/InferRSI?
> You can preview it locally before deciding whether to open a public PR.
> Choose “Keep private” (default) or “Preview trace”.

Skip the question if already answered, sharing is disabled, the user requested
offline or private work, or the run is unattended. Never ask during setup,
search rounds, status checks or report replay. Do not block delivery on an answer.
On refusal or silence stop without exporting, contacting GitHub or uploading.
Only on opt-in, open the installed `inferrsi-feedback` skill for the reported
session. Public submission requires separate approval of the exact preview,
independent of any upstream code PR.

## Gather evidence for a Task

Outside a managed campaign, when retrieval is allowed, run `find "<question>" --json`
through the CLI and open the selected hit with its returned `read_args`.
Add `--kinds case` for past observations. Browse sealed libraries
with `knowledge find` and source builds with `knowledge find --records`.
Use `read <ref> --revision <revision>` to list bundle resources and `read --resource
<key>` to read one. For exact bytes, use `knowledge read ID --resource KEY --revision REV
--output FILE` at the same source. `knowledge read --id` batches known materials. Use command help for flags.
Assess applicability to the actual workload. Add external sources when selected
by the user. Custom library or checkout metadata may require PyYAML.

## Coordinate a comparison

Use `plan --help` and `run --help`. Reuse approved scripts, revisions, workload,
criteria and budget. Only use the following standalone lookups outside a
campaign with retrieval enabled. For missing gates in a sealed library, find
`checkout:performance-ceiling-analysis` in `knowledge find`. Run
`read <ref> --revision <revision> --layer L2`, then reuse the pin with `--layer L3 --resource
playbooks/measurement/performance-ceiling-analysis/references/acceptance-criteria.md`.
In a source build, run `read inferrsi.common.skills.performance_ceiling_analysis
--material`, then run `read <ref> --revision <revision> --material --resource
references/acceptance-criteria.md`. Record supplied and derived values,
calibration and uncertainty. Use `plan` to preview. Freeze the gates
and preserve the declared SIAS plane before candidate search. Run within the
user's authorized scope.

Use one execution owner per campaign. Pass `--repo`, `--candidate-repo` and
output paths explicitly on the prepared runner. Use reviewed target scripts
for setup and pipelines, and forward slashes inside Windows command strings.
Keep the host's process ID, inspect progress, and cancel through that host.
After timeout or reconnect, inspect process state and evidence before retrying.

## Preserve the search path

For project and benchmark sessions, surface the local `trace/dashboard.html`
link when the CLI reports it at start and final. If a refresh failed, say the
snapshot may be stale. Respect the frozen knowledge condition. When submitting
a round, use the supported `--strategy`, `--alternative` and `--selection-reason`
fields for actual choices, and cite only relevant Read receipts with
`--knowledge-ref`. Never infer use from a search hit. Keep the local trace
private. Sharing even the counts in `trace/feedback.json` requires user approval.

## Inspect and explain

Use `dashboard --input <dir> --live --port 0` for an existing campaign and
open its returned URL through the host. Use `--output <file.html>` for an
offline dashboard.
Use `status --run-id <id> --output-dir <root>` for progress and `report` with
the same flags for HTML. Link the report and evidence. Report process state,
PASS / FAIL / INCONCLUSIVE, and goal acceptance separately. Limit claims to the
verified scope. Promotion, publication and new measurements require the user's scope.
