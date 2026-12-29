# InferRSI Box

Box controls an exclusively owned Python worker through a versioned local JSON
channel. The Python profile supports registered synchronous functions, direct
methods, and trusted standard-library generator context managers in managed
source modules. Registration names any retained aliases. Installing a candidate
assigns new code to those same function objects, so a retained alias or bound
method sees the new body.

A `Lab` owns the fixed parent source, starts the process, binds its startup
identity to the control channel, and verifies the whole old process domain is
empty before respawn. `Box` serializes commands and validates receipts. The
worker's `Endpoint` verifies the effective source and code objects and manages
the patch stack. The Harness supplies lifecycle and cleanup when it owns a
service. A Lab can route `check` through its engine's workload path and return
the same receipt with actual participant witnesses.

## Architecture

![InferRSI Box architecture. The controller uses the Lab to exchange commands and receipts with the worker over versioned local JSON. The worker endpoint dispatches patch transactions and collects execution witnesses. Optional engine adapters route native workloads.](../../../docs/assets/box-architecture-zh-CN.png)

The five operations are available through `inferrsi.box.control.Box`.

| Operation | Behavior |
| --- | --- |
| `source(module)` | Returns effective source, its hash, observed bindings, and active patch IDs. |
| `install(patch)` | Installs a `PatchSpec` containing module text or an opted-in source delta against its effective base. |
| `check(workload, payload)` | Runs an admitted workload and records output and per-target hits for that request. |
| `uninstall(patch_id=None)` | Reverses the top patch or the selected patch and its successors. |
| `reset(kind="state")` | Clears declared state and preserves installed code. Use `"respawn"` to verify process cleanup and start the fixed parent. |

Pass `operation_id` to retry the same admitted command and `expected` to
bind it to a specific instance and activation. Every committed mutation and
verified reversal advances the generation and creates a fresh activation.
`accept_evidence(receipt)` admits only a settled check from the current
activation. Call `close()` when finished and inspect its cleanup result.

Box orders patch imports (enforcing any opt-in `allowed_import` policy) and compiles candidate code during `prepare`.
At the commit safe point, CPython evaluates imports, constants, annotations,
and decorators. New functions use the live module dictionary as their global
namespace. The journal restores prior bindings on uninstall or rollback and
restores escaped nested functions when a compatible earlier version exists.
An unverifiable reversal isolates the participant until verified respawn.

- A nonempty `targets` list keeps the original body-only admission, including
  unchanged signatures, defaults, decorators, captured free variables and module bindings.
  An existing Python body can add or remove a local captured by its nested code
  when the worker can enumerate live closures and suspended frames at the safe point.
  Frozen heaps require a restart for these edits unless the worker enables
  [direct local calls](#local-edits-on-restricted-workers).
  Omit `targets` on the wire or pass `targets=()` for structural discovery.
  Box applies the enrolled target policy to the discovered definitions.
  Existing class-field annotation edits require structural discovery, even when
  the enrolled policy allows the qualified field name. A nonempty `targets` list
  selects executable bodies and cannot authorize annotation writes.
- Immediate annotation rebinding checks inspect the edited module and class
  bodies. Changes to bindings inside external providers are outside this source
  scan. The worker resolves loaded types at prepare and verifies them before
  publication. Cache invalidation covers class-keyed reader caches explicitly
  enrolled by their owner. A declared cache that cannot be verified refuses the
  update. External caches are outside the transaction's evidence.
- An existing `contextlib.contextmanager` keeps its wrapper, closure and aliases.
  The first body edit enrolls it for instrumentation. Box changes the captured
  generator's body and preserves its signature, suspension sites and cleanup
  boundaries. An unentered or suspended generator blocks switching and reversal.
  Frozen heaps require an adapter-owned snapshot taken before the freeze and
  coverage of generators created afterward. The safety rules for local captures
  also apply. Execution is witnessed on entry into the generator.
- The Ascend worker can update existing functions on the active side of
  `if HAS_TRITON and not envs.VLLM_BATCH_INVARIANT` in a body-only transaction.
  It checks the loaded configuration and source binding again at commit. The
  predicate, inactive branch and active branch's declarations stay fixed.
- Structural edits support compatible function signatures and defaults,
  declared constants, added functions and methods, and new auxiliary classes.
  New imports may load any importable module by default (matching `rsipod`):
  function-local imports execute lazily on call, and top-level imports bind into
  the managed module dictionary through the journal so `uninstall` removes those
  module bindings while retaining committed external modules in `sys.modules`
  (avoiding unsafe unloading of C extensions or custom-op registries). Under
  the default unrestricted import mode (`allowed_import=None`), Box uses a
  thread-local PEP 578 `sys.addaudithook` (`import` event, installed lazily
  once per process after a handshake check—cannot be removed once installed,
  and refuses the transaction with `restart_required` before execution if
  activation cannot be confirmed) plus the post-`exec` `sys.modules` diff
  (when the unit declares at least one import)—without mutating `sys.meta_path`
  or loader classes—so if an `install` or multi-rank group reversal fails after
  actually attempting a cold import (including mistyped top-level imports,
  called lazy imports, evicted native `_imp.create_dynamic` loads, or
  pure-Python `TORCH_LIBRARY` wrappers), Box fails closed to `in_doubt`.
  Uncalled function-local lazy imports and already-loaded imports do not fire
  the audit hook and still roll back cleanly (`rolled_back`), as do trusted
  pure-Python imports under an explicit `allowed_import` callback; pure-Python
  modules invoked solely via `importlib.import_module()` that raise before any
  nested `import` or native load are outside CPython's `import` audit event. Same-patch
  `action="create"` modules are still removed from `sys.modules` on `uninstall`.
  Callers that need a restricted import set may still pass an explicit
  `allowed_import` callback to `Endpoint` / `TransactionLog`, which enforces
  static preflight checks including unloaded-package `from`-imports. A surviving
  reference to a removed method
  must resolve to a callable fallback. Box also checks ordinary Python fallback
  signatures for unambiguous direct calls with fixed argument counts and names.
  General constructor changes, in-place JIT signature changes, star imports, and
  imports denied by an explicit `allowed_import` policy require a restart. JIT deletion requires the
  same caller and alias checks as Python definitions and clears launch hooks
  and caches.
  To switch a JIT signature in a live process, add a renamed kernel and update
  the wrapper in the same patch.
- `PatchSpec(action="create", base_hash=None, targets=())` creates a dotted,
  previously unused module in memory and executes its source at commit.
  `CompoundPatchSpec` orders both created and edited modules by their new
  imports and retires them in reverse. CPU workers
  opt in through an `Endpoint` `create_module_policy` callback returning the
  approved virtual source path. Native adapters derive that approval from
  their module allowlist or prefixes and source roots.

### Local edits on restricted workers

`ManagedModule` and `VllmConfig` accept two independent, disabled-by-default
options. Both use the existing target policy, safe point and patch stack.
CPU conformance covers these paths. Device qualification is separate.

- `allow_frozen_captures=True` permits direct, synchronous local helpers on
  frozen CPython 3.10–3.14 heaps. Keep workload admission closed through
  prepare and commit, as for other Box edits. Box checks the parent and
  candidate layouts, live frames and exact code references, including the
  instrumented variants and journal. An escaping helper or an unaccounted
  reference requires restart before installation. An unprovable reversal
  isolates the worker with `in_doubt`.
- `allow_source_deltas=True` enables bounded reconstruction. Pass the same
  flag to `discover_targets` when using it directly. Give the controller
  the sealed parent text for each participating module via `source_bases`.
  For these modules `source()` returns the digest, bindings and patch stack
  without the text. The controller and each worker independently verify the
  parent, apply the ranges and verify the candidate. Later edits use the
  active source until the corresponding patch is removed.

For example, with an opted-in Lab and a trusted parent containing
`return x + 1` in `f`, the following sends one replacement.

```python
from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec, SourceDelta
from inferrsi.box.protocol import source_hash

box = Box(lab, source_bases={module: parent})
identity = box.identity
start = parent.encode("utf-8").index(b"return x + 1")
candidate = parent.replace("return x + 1", "return x + 2", 1)
stop = start + len(b"return x + 1")
delta = SourceDelta(((start, stop, "return x + 2"),), source_hash(candidate))
result = box.install(PatchSpec(
    "increment", module, identity.instance_id, identity.generation,
    source_hash(parent), ("f",), delta,
))
```

Ranges are ordered, non-overlapping half-open byte intervals in the parent's
UTF-8 encoding. Replacement text totals at most 256 KiB per edit. Each parent
and rebuilt candidate may occupy up to 1 MiB, with at most 8 MiB of rebuilt
candidates per transaction. Full-text edits retain their 256 KiB limit and
encoded control frames retain their 2 MiB limit.

### Live instance fields

A structural edit can opt a class into constructor migration with
`PatchSpec(..., targets=(), repairs={"Layer": {}})`. Box recognizes
unconditional new assignments such as `self.enabled = False`,
`self.scratch = []` and `self.shards = frozenset()` in a direct Python
`__init__`. It creates a fresh default for each existing instance missing
the field and preserves existing values for tail additions. A literal field can
also be inserted before other unconditional ordinary field stores. Box checks
their order, rejects collisions on live objects, and inserts the new key in its
cold-construction position. A helper call, an opaque setter, a dependency on
the new field, or an early return that could bypass it requires restart.
Non-tail edits also require a provable literal identity. Box refuses a default
when creating it separately could break sharing with a compiler constant.

An existing immutable scalar or empty immutable default can be replaced when the
participant has tracked that field since construction. An adapter with authoritative
write history supplies a read-only `Endpoint(pristine_field=...)` predicate. Its
`(instance, field_name)` result must be exactly `True` only if the original binding
has never been written again. Box also checks the exact type and serialized value
at prepare and commit. Missing history, including on native adapters without a
history provider, requires restart for existing instances. On uninstall, Box restores
the original binding on existing objects and the parent default on objects born
under the patch. Mutable old defaults require restart.

A new optional keyword-only argument is supported when the original constructor
only stores its arguments or literals into plain fields, with an ordinary
setter and no `**kwargs`. This preserves old argument binding, including the
identity of existing positional and keyword defaults. A constructor that calls
helpers, uses descriptors, or otherwise inspects its frame can keep its
signature and initialize a new field from existing input at the end. For
example, set the limit in the configuration before constructing new layers
and source the same limit from each existing layer's configuration in its
repair. Replacing an enrolled field after construction enters `in_doubt`
on uninstall if the original installed binding is no longer there.

For a computed value or an existing reference, specify the binding for each
live instance explicitly. The following example copies a per-layer flag,
rewires a group reference and initializes a scalar. New instances run the
candidate constructor with their actual arguments. The Lab must select values
equivalent to its candidate and admit computations whose only new effect is
the declared field assignment.

```python
repairs = {
    "Layer": {
        "enabled": {"from": "instance.config.enabled"},
        "group": {"from": "worker.model_runner.copy_group"},
        "max_decode_tokens": {"value": 4},
    }
}
```

The Lab supplies its authoritative object tree through `Endpoint(repair_root=...)`.
The vLLM worker adapter enrolls its model runner and vLLM config as
`worker.model_runner` and `worker.vllm_config`. The root must reach every live
instance it serves through direct Python attribute storage, Python slots, or
members of dict, list, tuple, set, frozenset and deque containers. The census
reads the built-in storage of their subclasses, including `defaultdict`,
`Counter` and `OrderedDict`, alongside subclass attributes and slots. Each path
reads ordinary dictionary keys or instance dictionary entries. Resolution repeats at commit and the installation receipt
reports the matched instances and field writes under `instance_repairs`;
multi-rank receipts carry the counts for each participant. Zero matches allow
the constructor edit to serve future instances.

An existing standard-library dataclass with default generation settings can
append optional fields initialized to `None` or `field(default_factory=dict)`.
This is a structural edit and needs no explicit `repairs` rule. Box keeps the
class identity, updates its generated constructor, comparison, representation
and field metadata, and backfills each enrolled instance with its own defaults.
It checks that the participant can account for every live instance before any
write. Uninstall restores the original class bindings and removes the fields
on tracked live objects, including objects created while the edit was active.
Unverified object coverage, class layouts or generated bindings require restart.
Candidate fields changed by application code or an unverified reversal isolate
the Box with `in_doubt`. This contract is covered by CPU conformance tests.

The journal restores reference identity and removes newly introduced fields,
including fields written on objects constructed during the patch. Instances hold
their own private rollback metadata while enrolled, so cyclic references to a
layer can be collected when the application drops it. The journal removes the
metadata on reversal and checks its identity along with the field bindings.
Replacing a managed binding or keeping new data in an automatic default makes reversal
indeterminate. The initial profile supports weak-referenceable instances with
ordinary attribute dictionaries, including plain fields on `torch.nn.Module`.
At prepare and commit, Box checks the identity, source and method resolution
order of every existing subclass, including classes without live instances.
If a subclass is defined after commit, calling the patched initializer on it
requires restart. A source method with a lexical `__class__` cell can
attest to its class. For a class without such a method, the participant can
pass `class_witnesses={"Layer": original_layer}` to `ManagedModule`, using the
class object retained when the module was imported. Each overriding initializer
must unconditionally call the next initializer and use ordinary independent
field stores. Box verifies
the selected branch for conditionally defined classes and checks active parent
and derived constructor frames before changing or removing a patch.

A class that inherits a source-backed Python initializer can add a thin
`__init__` that forwards the original arguments to `super().__init__` and then
assigns new fields. The inherited initializer must return only `None` on normal
exits, and `super()` in the thin initializer must reach the same verified parent
function for every enrolled subclass. Uninstall removes the method, restores
inherited dispatch, and removes the new fields on both preexisting and newly
constructed instances.
A retained reference to the added constructor makes reversal indeterminate on
uninstall, failed installation and multi-rank rollback.
Unverified classes, ambiguous forwarding, overlapping constructor edits, custom
field accessors, and parameter and submodule registration require restart.
Buffer registration requires restart outside the non-persistent CPU attachment
described below. Tensor storage, graph capture and distributed communication
need their own device validation.

The Lab declares reset items, admits trusted candidate sources, and owns
quiescence. During native construction and journal reversal, Box checks existing containers
reachable through built-in containers in managed namespaces, including dict key order.
A failed construction also checks the attribute dicts of live objects reachable from
managed namespaces. The profile's `RequestState` snapshots, restores, and resets the
state it owns. A clean `rolled_back` receipt requires all of these checks; any other
observed change returns `in_doubt` and isolates the Box until a verified respawn.
Effects Box cannot observe, such as files, devices, or objects reachable only through
C extensions, remain the responsibility of the Lab's candidate admission.

Python witnesses count AST-inserted hits and keep the canonical `code_hash`. Native
JIT witnesses report launches and compiled cache entries. The JIT rebuild runs
after Python declarations have been bound so caller discovery sees new kernels.
Device launches occur in the admitted workload. Source receipts
include a deterministic `structure_hash`, and mutation receipts include
`structure_hashes` by module. The native coordinator checks those hashes
across worker ranks. Box controls registered Python bindings and the reset
items declared by the Lab.

The protocol limits full-text edits to 256 KiB and frames to 2 MiB.
See [source deltas](#local-edits-on-restricted-workers) for larger managed modules.
If the participant is lost or a receipt is incomplete, late, or inconsistent,
the controller returns `in_doubt` and closes admission until verified respawn.

Protocol v1 can carry `details.failure_diagnostics` alongside participant
evidence. The native vLLM controller reports the RPC phase, registered rank and
role, error code, and mismatched field names. It retains up to 32 entries within
16 KiB and counts omitted entries. A verified rejection leaves the activation
unchanged. A verified full rollback advances the activation to the restored
state. An `in_doubt` result leaves the activation unchanged and isolates the Box.

Managed service attempts retain Box transaction dispatches and outcomes under
`box-transactions/`. Recovery records reference the attempt's transaction
evidence by checksum. Late results are archived with their original transaction.
Public diagnostics expose phase, role, rank, error code, field names, and state.

### Non-persistent CPU buffer attachment

A trusted eager CPU participant enables this primitive by constructing an
`Endpoint` or `WorkerService` in-process with `allow_buffer_attachments=True`.
The flag defaults to `False`, including for native worker boot.
Once enabled, Box admits attachments for managed modules and targets that satisfy
the constructor, buffer registration and CPU tensor checks. The participant owns the
step gap and the target modules' inventory and storage lifetimes through the transaction.

An edit declares its buffer attachments in `PatchSpec.attach_buffers`.

```python
attach_buffers={"Layer": {
    "derived": {"derive": "clone_buffer", "source": "loaded", "persistent": False},
}}
```

The existing direct constructor appends
`self.register_buffer("derived", self.loaded.clone(), persistent=False)`.
Box verifies this against the declaration, clones the registered CPU input and
journals the new slot and non-persistent flag alongside the source edit.
It rechecks the live instance identities, input versions, registry slots and
registration hooks at the drained vote before group commit. Each participant's
install receipt reports its instances and writes in `buffer_attachments`.

Uninstall checks tensor identity, storage, metadata, write version and content.
After collective settlement releases the rollback checkpoint, the worker
verifies that both the Python tensor and its underlying storage have expired.
A retained tensor or storage view keeps the group isolated as `in_doubt`.
Buffer attachment covers fresh, ordinary CPU tensors.

Install CPU PyTorch in the test environment, then run the two-participant regression
with `python -m pytest -rs tests/box/vllm_common/test_attach_buffer.py`.

Run `python -m pytest tests/box` to verify CPU behavior. The subprocess
suite uses a private local socket on POSIX and the Harness foreground process
supervisor.

For native vLLM serving with eager Ascend workers, see the
[vLLM-Ascend adapter](repos/vllm_ascend/README.md#native-vllm-serving).
For native `vllm serve --omni` Diffusion serving on Ascend NPU, see the
[vLLM-Omni adapter](repos/vllm_omni/README.md).

## Acknowledgements

InferRSI Box is inspired by [RSIPod](https://github.com/hao-ai-lab/rsipod)
(`hao-ai-lab/rsipod`), a live hot-reload runtime for production ML engines.
