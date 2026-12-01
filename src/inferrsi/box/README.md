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

Candidate modules are parsed and compiled using the worker's module semantics.
The initial profile requires unchanged signatures, defaults, decorators,
closures, and module bindings. New global or attribute dependencies, dynamic namespaces, shared-state writes
and initialization changes require an independent launch. The Lab declares the expected reset items and admits trusted
candidate sources and owns quiescence. A worker receiving a workload must keep
all managed execution within that admitted lifetime. Witnesses use AST
first-line hit counting (`__inferrsi_box_hit__`) with lock-protected window
deltas across threads while keeping `describe()["code_hash"]` computed on the
uninstrumented canonical bytecode. `Endpoint` and `TransactionLog` also accept
optional `module_resolver` and `observe_check` hooks for engine adapters (such
as `inferrsi.box.repos.vllm_ascend`) while remaining backward-compatible with
fixed-module CPU workers. Box takes no
ownership of model weights or engine state beyond the registered profile.

The protocol limits a module's UTF-8 source to 256 KiB and a frame to 2 MiB.
If the participant is lost or a receipt is incomplete, late, or inconsistent,
the controller returns `in_doubt` and closes admission until verified respawn.

Run `python -m pytest tests/box` to verify the CPU profile. The subprocess
suite uses a private local socket on POSIX and the Harness foreground process
supervisor.

For native vLLM serving with a single eager Ascend worker, see the
[vLLM-Ascend adapter](repos/vllm_ascend/README.md#native-vllm-serving).
