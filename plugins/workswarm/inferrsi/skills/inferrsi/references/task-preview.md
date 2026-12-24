# Read-only task preview

Choose the execution location before resolving any task path:

| Host route | Local preview support and entry |
| --- | --- |
| `codex.local` | Resolve `scripts/inferrsi.py` from the installed Skill; use the host executor. |
| `dsh.local` | Resolve the same installed launcher; use the local session executor. |
| `workswarm.backend` | Call `inferrsi_runtime_info({})`, require `success`, and pass its absolute `launcher` to the backend executor. |
| `dsh.ssh` | Keep the existing remote CLI allowlist. `find` is supported; `plugin`, `task` and `evaluate` are not. Report "remote does not support this operation"; never fall back to a local path or interpreter. |

Runtime support, host support and current session authorization must all permit
the operation. Discovery does not grant filesystem access or execution authority.
Keep the interpreter, launcher and execution location fixed for this request.

1. Use Python 3.10+ with `-X utf8` and the installed launcher to run
   `plugin capabilities --json`. Do not install dependencies, connect SSH or
   inspect hardware as a side effect of discovery.
2. Require a valid v1 envelope: integer `protocol_major=1`, nonnegative integer
   `protocol_minor`, nonempty `runtime_version`, and `content_sha256` containing
   64 lowercase hexadecimal digits for a bundle (`null` only for source/wheel).
   Operation IDs must be unique, with nonempty ID/schema/effect strings,
   boolean `available`, and a required `reason_code` (null when available,
   nonempty when unavailable). For preview recognize only `id=task.preview`,
   `effect=read_only`, `input_schema=inferrsi.task.v1` and
   `output_schema=inferrsi.task-preview.v1`. Ignore extra compatible-minor fields
   and unknown operations. A malformed envelope or unknown major disables new
   calls: show the unsupported version/operation, rather than guessing a fallback.
3. If preview is unavailable, report its reason, such as `missing_pyyaml`.
   Let the user choose dependency repair in the same interpreter. If capability
   discovery itself returns a confirmed unknown-command error from an old
   bundle, try its existing `task preview <authorized-file> --json` command.
   Missing executables, malformed JSON, permission errors and uncertain delivery
   are not old-version signals.
4. For file input, pass its authorized absolute path as one argv element to
   `task preview <file> --json`. For an inline Task v1 draft, pass UTF-8 YAML or
   JSON bytes on stdin to `task preview --stdin --base-dir <absolute-cwd> --json`.
   Use the authorized execution-side cwd as the path base. Construct an argv
   array; never interpolate form values into shell code. Inline input is bounded
   to 64 KiB and creates no temporary task file. If an old bundle lacks stdin,
   offer file preview; do not silently create a file or guess the path base.
5. Read the actual CLI result and exit code. Valid incomplete drafts exit 0;
   invalid documents exit 1; invocation failures exit 2. Show `errors`, ordered
   `blockers`, effective `task` values and `sources` as relevant. Keep missing
   requirements missing. `execution="not started"` means preview only, not an
   accepted task, a performance result or permission to run.

## Recover a missing reply

Retain the original host conversation and, when supplied, `request_id`. After
delivery or tool completion becomes uncertain, inspect that conversation's
messages and tool receipts before sending anything again. A located success
receipt supplies the result; a located failure supplies the error. If delivery
cannot be confirmed, report "delivery unknown" and require an explicit user
choice before resending the read-only preview. Never automatically resend or
start an experiment. After reconnection, verify the bundle and capability
identity again; do not switch interpreters or runtimes silently.

For later execution workflows, retain their original attempt and inspect its
record; a preview request ID or an SSH connection ID is not an execution attempt.
Cancelling a host tool or SSH channel does not prove a target task stopped.
