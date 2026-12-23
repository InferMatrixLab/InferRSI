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

The initial operation list contains only `task.preview`, using file or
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

## Opt in to Find and Read

Ordinary local Find and pinned Read still work without a session or a new
approval. The `local_library` requirement includes a source checkout. Only
condition-aware record decisions (`--purpose`) need an installed
knowledge generation. Building a plugin with only the runtime does not create
one. Use the same approved execution location throughout a lookup.

```text
inferrsi plugin capabilities --operation-modes --json
inferrsi plugin invoke standalone_local find "CUDA graph replay" --limit 3
inferrsi plugin capabilities --operation-modes --session DIR --json
inferrsi plugin invoke session_bound find "CUDA graph replay" --session DIR --limit 3
```

For a bundled Codex or local DSH launcher, replace `inferrsi` with
`python -X utf8 <installed-launcher>`. Send arguments as a vector. To open an
item, prepend the same three arguments (`plugin`, `invoke`, the selected mode)
to its entire `read_args`. Do the same for `next_read_args` when present.
Keep the revision, budget and binding intact. No command strings or secrets
are needed. DSH SSH has no discovery or invocation route for these modes.
Keep the existing remote allowlist even if a local bundle supports a mode.

The opt-in v1.2 response adds `operation_modes_schema=1` and an
`operation_modes` array. Each group has one stable `id` (`knowledge.find`
or `knowledge.read`) and a `modes` array. The runtime generates and checks
both from [one contract](../../../src/inferrsi/apps/cli/operation_modes.py).
The legacy `operations` IDs are disjoint. The separate guidance switch and
`knowledge.directory` do not enable either operation.

| Mode | Input and output | Effect and requirements |
| --- | --- | --- |
| `standalone_local` | A local query returns pinned matches. Read takes a pinned target and returns a material slice. | `read_only` against the current local library. No session creation. |
| `session_bound` | A scoped query returns matches with a search receipt. Read also needs the current search reference and retains its own receipt. | `session_write` subject to the session's source policy, diagnosis, generation and remaining budget. |

Discovery with `--session DIR` selects a context without opening that directory.
`available` describes the handler in that context. It grants no access.
Hosts with a task must suppress standalone actions and supply the actual
session. An unrelated CLI process cannot infer another process's restrictions.
Use environment isolation when required. Both modes disable external search.
For a new task, repeat Find and Read inside it. An old reference, including
one from an earlier condition epoch, cannot authorize a new read.

Each invocation discovers and validates again at the selected launcher. Do
not reuse discovery across installs, locations or reconnects, even for equal
versions or null digests. To require a particular bundle, insert
`--expect-runtime VERSION SHA256` before the mode. An unknown digest cannot
satisfy a pin. Require major 1, minor at least 2, schema 1, unique IDs and
modes, and the selected mode's exact effect, schemas and versioned
`requires` list. Ignore additive fields. A missing session reports
`session_required`. Unknown requirements disable the affected mode.
On rejection (exit 2), stop. Never retry through the directory, v1 or a
different location. If delivery is uncertain, inspect existing receipts first.

An explicit local Find can include `scope_hints`. These summarize only
warnings already released on this page. Single known conflicts indicate
evidence outside scope. Unverified fields can reflect a range, a missing
declaration or incomplete input. Mixed or unfamiliar causes only advise
checking sources. No hint identifies a filtered item, asserts applicability
or asks the caller to change facts. No hint also proves nothing about coverage.

## Optimization components

The default response above remains protocol 1.0. A host that understands
the extension can select `INFERRSI_AGENT_GUIDANCE=1` for each invocation of
one task. The Codex `inferrsi-autonomous` Skill sets it on its own launcher.
Keep it unset for legacy clients. The runtime never saves the preference.

`plugin capabilities --json` then reports protocol 1.1, a `skill_reference`
relative to the installed `skills/inferrsi` directory and a `cli_actions`
array. Each action describes its component, stable ID, command, purpose,
effect, prerequisites (`requires`), input synopsis and result (`returns`).
These are CLI bindings, separate from the versioned adapter `operations`.
Inspect command help for the full argument contract. The runtime still checks
task permissions, frozen inputs, budget and current state on every operation.

| Component | Purpose | Possible effects |
| --- | --- | --- |
| Session | Inspect status or a verified round, wait, recover, refresh or resume | Observation, local CPU replay for status hints, session writes or device work |
| Knowledge | Expose authorized text files and cite individual selections | Session writes |
| Profiler | Summarize an existing capture or request a permitted capture | Offline CPU or device work |
| Analyzer | Compare profiles and retain a measured diagnosis | Offline CPU or session writes |
| Evaluation | Measure the baseline, screen or evaluate candidates and independently retest | Device work |

Only `session status --session DIR` can add an optional view. Before
submitting work, read the original status in `receipt` if the wrapper is
present. The adjacent `agent_guidance` object carries `schema_version: 1`,
evidence sources and optional suggestions. A missing hint returns the original
status unchanged. A pending attempt has no new hint. Device availability stays
unknown. A summary suggestion requires replaying the retained profile with
its pinned decoder on the local CPU. The receipt alone is insufficient.
Guidance does not change exit codes, authorization or verdicts.
`status --round-receipt N`, `round`, `wait` and `final` keep their original
results with either setting.

The `observe` effect for `session.status` applies to the exact invocation
`session status --session DIR`. If frozen inputs change during a pending
attempt, this command reports an error and preserves the session files.
The legacy `benchmarks session status --session DIR` can instead settle that
attempt as `INCONCLUSIVE` and block the session. Both commands can exit 2.

`observe` means the query leaves session files unchanged. CPU time can vary.
With guidance enabled, a status query can decode the latest capture or replay
all baseline and candidate captures in a comparison. Cost grows with trace
count and size. Use guided status at decision points. For frequent polling,
use the regular CLI with `INFERRSI_AGENT_GUIDANCE` unset to skip hint replay.

For `profile compare --directory DIR --manifest FILE --bindings-sha256 SHA256`,
use the comparison manifest as `FILE`. Obtain the SHA-256 of
`profile-evidence/diagnostic-bindings.json` from an independently frozen
workload record. Do not derive the expected digest from the files under test.
The host can supply this trusted value to status via
`INFERRSI_PROFILE_BINDINGS_SHA256`. A `compare_profiles` hint lists
`env:INFERRSI_PROFILE_BINDINGS_SHA256` in `sources` without exposing its value.
This identifies the input channel. Status cannot verify how the caller obtained
the digest. The comparison command still requires the explicit flag for
available evidence. Check `evidence.status` even on exit 0.

In an eligible session, `knowledge directory --session DIR` materializes
read-only local copies of authorized catalog text under the session. It
returns a directory ID, path, counts and inventory reference. File permissions
discourage edits. Integrity is checked again when a file is cited. Use your
own local search tools. Both commands below register evidence in the session.

| Command | `reference.kind` | How to use the result |
| --- | --- | --- |
| `knowledge directory --session DIR` | `knowledge_directory` | Search under `path`. A round rejects the inventory's `reference.path` before execution. |
| `knowledge directory --session DIR --cite ID/FILE` | `delivered_context` | For a file that influenced the candidate, pass this `reference.path` to `session round --knowledge-ref`. |

Use the returned `id` for `ID` and the file path relative to `path` for
`FILE`. In the `candidate.evaluate` input synopsis, `RECEIPT` is the
`reference.path` from the citation. Repeat `--knowledge-ref RECEIPT` for
each file used, or omit it when no files were used. The inventory alone
does not establish that a file was read.
Search terms remain local. A new diagnosis requires a new directory.
Knowledge-off sessions, pending attempts and all service sessions (including
attempt-scoped services) cannot use this entry and receive no directory hint.
The session lock protects registration of both references. Files
become visible at the returned path after registration. If the process exits,
the next eligible directory or citation request reconciles the pending capture
with the registered path and digest before cleaning up or finishing publication.
While an evaluation is pending, both requests leave the recovery marker and
files untouched. Recovery checks every inventory entry even if the directory
has already been renamed. Missing, modified or linked files leave the pending
marker and registration intact.
Status does not perform this recovery. Existing Find and Read commands retain
their own rules.

The directory response's `omitted` count matches the retained inventory's
`omissions` list. Each skipped catalog entry or resource has a reason code
and, when safe, its catalog reference and relative path. This includes
duplicates and file name collisions. If one entry needs a file where another
needs a directory, the first keeps its place. The later entry is skipped with
`path_collision`, including when the names differ only in case. Other files
remain available. The list excludes skipped content, private paths and
diagnostic details. Only files in `items` can be cited.
