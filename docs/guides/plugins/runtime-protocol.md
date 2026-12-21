# Plugin runtime protocol

Native plugins enter the bundled runtime through its CLI. Query its supported
operations before choosing a versioned operation:

```text
python -X utf8 <installed-launcher> plugin capabilities --json
```

Source and wheel installations also support `inferrsi plugin capabilities --json`.
Discovery needs no project configuration, network, remote connection or execution
authorization. It inspects the current runtime's installed YAML dependency and
does not start a task. `--plugin-info` retains its existing launcher/interpreter
and bundle information; capability discovery is a separate command.

```json
{
  "protocol_major": 1,
  "protocol_minor": 0,
  "runtime_version": "<runtime-version>",
  "content_sha256": null,
  "operations": [{
    "id": "task.preview",
    "effect": "read_only",
    "input_schema": "inferrsi.task.v1",
    "output_schema": "inferrsi.task-preview.v1",
    "available": true,
    "reason_code": null
  }]
}
```

All shown fields are required. `protocol_major` is integer 1 and `protocol_minor`
is a nonnegative integer. The runtime version is a nonempty string. A bundled
launcher supplies the version and content identity from its runtime manifest:
`content_sha256` is then 64 lowercase hexadecimal digits. Source/wheel invocations
without a bundle identity report `null`. A missing or malformed bundled digest,
or a runtime version mismatch, fails with exit 2; it does not fall back to a
source identity. The digest identifies bundle content, not project authorization
or a fresh integrity audit of all installed files.

Operation IDs are unique. Each operation's ID, input/output schema identifiers
and effect are nonempty strings. `available` is boolean; an available operation
has `reason_code=null`, while an unavailable one has a nonempty machine code.
Without importable PyYAML, discovery still exits 0 and reports preview as
`available=false, reason_code="missing_pyyaml"`.

### Choose an optimization mode

Ordinary optimization requests and explicit requests for the original mode
use the original InferRSI Skill. For an explicit request such as
“用 InferRSI 自主编排模式优化这个项目”, Codex can select the
[inferrsi-autonomous Skill](../../../plugins/inferrsi/skills/inferrsi-autonomous/SKILL.md).
Its launcher enables guidance only for the invoked process. A host that
cannot route Skills can make the same choice explicitly.

For clients that understand the extended output, the host sets
`INFERRSI_AGENT_GUIDANCE=1` for each invocation in the opted-in task.
Unset or other values keep protocol 1.0, the default Skill and legacy results.
Version 1.1 adds `cli_actions` and `skill_reference`. At task start the host
loads the [companion guide](../../../plugins/inferrsi/skills/inferrsi/references/agent-trace.md)
named by `skill_reference` relative to the installed plugin's `skills/inferrsi/`
directory. The opt-in `read --task task-performance` also points to the guide
alongside the unchanged installed instructions. Hosts using a source or wheel
runtime can supply the matching guide from the same release.
Each entry lists an ID such as `candidate.evaluate`, a command prefix such as
`session round`, its principal effect, typical `inputs` and what it `returns`.
Use the matching CLI help for all flags and local requirements.
The directory does not convey authorization, guarantee a valid action at this
instant or introduce new RPCs.
When guidance applies, Apps returns `{"receipt": <original>, "agent_guidance":
{"schema_version": 1, ...}}` after normal validation. Without guidance the
original result is returned directly. The opt-in host can consume hints on
start, status, diagnosis, baseline, round and wait. Only eligible resident Box
sessions advertise async submission. Recheck admission on each call.

For eligible rounds, `agent_guidance.before_wait.after_work` asks the host
to reconsider useful, independent work when execution starts or a work item
finishes. Keep a single observer of the original completion handle. The
optional `before_wait.evaluation_window` has the following fields.

| Field | Meaning |
|---|---|
| `sample_count` | Up to five recent completed comparable rounds in this session. |
| `typical_seconds` | Median evaluator runtime. Null without usable history. |
| `elapsed_seconds` | Age since the attempt's local execution marker. Null before a matched start. |
| `remaining_seconds` | Positive difference between typical and elapsed time, otherwise null. |
| `past_estimate` | Present and true when execution has reached or exceeded the estimate. |
| `caution` | A reminder to prefer interruptible work when there is only one sample. |

Only complete evaluations count. A speed target miss can count if the
quality check passed. Ignore different stages, reference epochs and
conditions. Queue time, model latency, budgets and final tests stay separate.
An opt-in `trace span-end` can wrap its original event receipt with fresh
guidance during a matched pending round. Pair the original IDs, including
`--attempt ID` for async Box. There is no extra submission, polling timer
or scheduling permission. For split hosts use the
[remote timing guidance](../../../plugins/inferrsi/skills/inferrsi/references/agent-trace.md#decide-before-waiting).
Trace reports measure observed intervals only.

During eligible search, `agent_guidance.knowledge` offers one operation,
`knowledge directory --session DIR`. It exports authorized local catalog text
into a fresh directory under that session. The response includes its ID, path,
snapshot ID, groups, file count and size. Discovery does no retrieval. The
agent chooses the search tool, questions and sources. The directory records
availability only. Individual shell commands require host observation.

Use `knowledge directory --session DIR --cite ID/FILE` to retain an exact file
under the current diagnosis, then pass its `reference.path` to the round via
`--knowledge-ref`. Only cited material is recorded as a selected delivery.
Previously delivered files remain on disk. Isolate sessions at the host,
mount only the authorized directory for a helper, and never share it with
a knowledge-disabled task. Directory export and citation are unavailable
while pending, after the search budget, or in service reuse sessions that
require fingerprint-free evidence. Frozen mandatory checks, the existing
service retrieval protocol and the default CLI remain in force.

In an ordinary project, the host can attest explicit assignment permission with
`INFERRSI_AGENT_TASK_DELEGATION=1` and actual subtask isolation with
`INFERRSI_AGENT_ISOLATED=1`. Both are required for a delegation suggestion.
These are advisory inputs only. They do not grant access, start processes or
relax managed knowledge checks. Packaged tasks never receive that suggestion.
Unset `INFERRSI_AGENT_GUIDANCE` or set it to `0` to return to the default
procedure, responses and Dashboard without automatic tracing. Neither a
previous trace nor `INFERRSI_TRACE_WORK_ID` enables this mode. Explicit trace
events and read-only `trace report` remain available in either mode. Never parse
`agent_trace.jsonl` as a result, proof of permission, or publication criterion.

The typed operation list contains only `task.preview`, using file or
[stdin task input](../task-input.md#preview-inline-input). Runtime availability
is only one prerequisite: the host must support the operation and input location,
and the current session must authorize access. In particular, this local runtime
response does not grant DSH SSH support or task cancellation.

Adapters must reject an unknown major, and call only recognized operation IDs,
schemas and effects. Compatible minor versions may add fields and operations
that older adapters ignore. Unknown-command errors from old bundles may select
their existing file preview; malformed responses and unknown delivery state are
not evidence of an old bundle. Native adapter integration and host acceptance
are tracked separately from these runtime contracts.
