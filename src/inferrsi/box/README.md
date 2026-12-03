# InferRSI Box

Box controls an exclusively owned Python worker through a versioned local JSON
channel. The initial profile supports registered synchronous Python functions
and direct methods in managed source modules. Registration names any retained
aliases. Installing a candidate assigns new code to those same function
objects, so a retained alias or bound method sees the new body.

A `Lab` owns the fixed parent source, starts the process, binds its startup
identity to the control channel, and verifies the whole old process domain is
empty before respawn. `Box` serializes commands and validates receipts. The
worker's `Endpoint` verifies the effective source and code objects and manages
the patch stack. The Harness supplies lifecycle and cleanup when it owns a
service. A Lab can route `check` through its engine's workload path and return
the same receipt with actual participant witnesses.

## Architecture

```mermaid
flowchart TD
    Caller["Caller"]
    Box["Box (serializes commands, validates receipts)"]
    Lab["Lab (starts and cleans up process domain)"]

    subgraph Worker["Owned Worker Process"]
        Endpoint["Endpoint"]
        TxLog["TransactionLog (patch apply/reversal)"]
        Code["Managed Code"]
        Workloads["Registered Workloads"]
    end

    Caller --> Box
    Box --> Lab
    Lab <-->|"versioned local JSON commands/receipts"| Endpoint
    Endpoint --> TxLog
    TxLog --> Code
    Endpoint -->|"observes for check receipt witnesses"| Workloads
```

The five operations are available through `inferrsi.box.control.Box`.

| Operation | Behavior |
| --- | --- |
| `source(module)` | Returns effective source, its hash, observed bindings, and active patch IDs. |
| `install(patch)` | Installs a full-module `PatchSpec` against its worker and effective base. |
| `check(workload, payload)` | Runs an admitted workload and records output and per-target hits for that request. |
| `uninstall(patch_id=None)` | Reverses the top patch or the selected patch and its successors. |
| `reset(kind="state")` | Clears declared state and preserves installed code. Use `"respawn"` to verify process cleanup and start the fixed parent. |

Pass `operation_id` to retry the same admitted command and `expected` to
bind it to a specific instance and activation. Every committed mutation and
verified reversal advances the generation and creates a fresh activation.
`accept_evidence(receipt)` admits only a settled check from the current
activation. Call `close()` when finished and inspect its cleanup result.

Box parses and compiles candidates in `prepare`. It resolves imports and
decorators from already loaded namespaces or staged declarations without
running them. During commit, new functions use the actual module dictionary
as their global namespace. A journal restores prior object identities on
uninstall or rollback, including the inverse of a partially settled group
uninstall.

- A nonempty `targets` list keeps the original body-only admission, including
  unchanged signatures, defaults, decorators, closures, and module bindings.
  Omit `targets` on the wire or pass `targets=()` for structural discovery.
  Box applies the enrolled target policy to the discovered definitions.
- Structural edits support compatible function signatures and defaults,
  declared constants, imports from loaded or same-patch modules, and added
  functions and methods. Supported auxiliary classes and decorators use
  verified construction semantics. A surviving reference to a removed method
  must resolve to a callable fallback. Box also checks ordinary Python fallback
  signatures for unambiguous direct calls with fixed argument counts and names.
  In-place constructor or JIT signature changes, direct JIT deletion, and
  unresolved cold imports require a restart.
  To switch a JIT signature in a live process, add a renamed kernel and update
  the wrapper in the same patch.
- `PatchSpec(action="create", base_hash=None, targets=())` creates a dotted,
  previously unused module in memory. `CompoundPatchSpec` orders staged
  dependencies before their callers and retires them in reverse. CPU workers
  opt in through an `Endpoint` `create_module_policy` callback returning the
  approved virtual source path. Native adapters derive that approval from
  their module allowlist or prefixes and source roots.

The Lab declares reset items, admits trusted candidate sources, and owns
quiescence. Each managed workload stays within its admitted lifetime. Python
witnesses count AST-inserted hits and keep the canonical `code_hash`. Native
JIT witnesses report launches and compiled cache entries. Source receipts
include a deterministic `structure_hash`, and mutation receipts include
`structure_hashes` by module. The native coordinator checks those hashes
across worker ranks. Box controls registered Python bindings and the reset
items declared by the Lab.

The protocol limits a module's UTF-8 source to 256 KiB and a frame to 2 MiB.
If the participant is lost or a receipt is incomplete, late, or inconsistent,
the controller returns `in_doubt` and closes admission until verified respawn.

Run `python -m pytest tests/box` to verify the CPU profile. The subprocess
suite uses a private local socket on POSIX and the Harness foreground process
supervisor.

For native vLLM serving with eager Ascend workers, see the
[vLLM-Ascend adapter](repos/vllm_ascend/README.md#native-vllm-serving).
For native `vllm serve --omni` Diffusion serving on Ascend NPU, see the
[vLLM-Omni adapter](repos/vllm_omni/README.md).
