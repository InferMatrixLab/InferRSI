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

For clients that understand the extended output, the host sets
`INFERRSI_AGENT_GUIDANCE=1` for each invocation in the opted-in task.
Other values keep protocol 1.0 and legacy results. Version 1.1 adds
`cli_actions`, including component, purpose and prerequisites.
Each entry lists an ID such as `candidate.evaluate`, a command prefix such as
`session round`, its principal effect, typical `inputs` and what it `returns`.
Use the matching CLI help for all flags and local requirements.
In a managed task, bind Find and Read to the session
and execute the returned `read_args` directly. The directory does not convey
authorization, guarantee a valid action at this instant or introduce new RPCs.
When guidance applies, Apps returns `{"receipt": <original>, "agent_guidance":
{"schema_version": 1, ...}}` after normal validation. Without guidance the
original result is returned directly. The opt-in host can consume hints on
start, status, diagnosis, baseline, round and wait. Only eligible resident Box
sessions advertise async submission. Recheck admission on each call.

In an ordinary project, the host can attest explicit assignment permission with
`INFERRSI_AGENT_TASK_DELEGATION=1` and actual subtask isolation with
`INFERRSI_AGENT_ISOLATED=1`. Both are required for a delegation suggestion.
These are advisory inputs only. They do not grant access, start processes or
relax managed knowledge checks. Packaged tasks never receive that suggestion.
Set `INFERRSI_AGENT_GUIDANCE=0` to disable both hints and automatic tracing
even when a trace already exists. Never parse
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
