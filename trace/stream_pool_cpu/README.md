# Replay a scheduler change on CPU

This opt-in [Slice 2.1 task](https://github.com/InferMatrixLab/InferRSI/issues/1687)
runs the real vLLM V1 scheduler and its KV cache manager. A local configuration
describes a small text model. There is no model download, tokenizer, inference,
device lease or service session. The model feedback comes from a fixed token tape.

**Synthetic contract data, not a hardware result.** A successful run verifies
the host checks for this task. It conveys no service eligibility or performance claim.

For a retained KV manager candidate, see the [KV cache precheck](kv-precheck.md).
It uses this CPU environment and checks host edits against a task-selected baseline.

For the separate, dependency-light CPU service lifecycle in Slice 2.2, see
[Settle one synchronous CPU round](settlement.md). To include one independent
native retest and exercise lost replies, see [Rehearse a CPU Final](final.md).
Neither example requires a scheduler installation.

For two multi-stage sessions and one search-wide Final, see
[Select a candidate across two CPU sessions](paired-search.md).

## Prepare an isolated environment

Use Linux x86-64 with system CPython 3.12 at `/usr/bin/python3.12`, `uv`, `curl`,
`bubblewrap` and `strace`. The host must allow unprivileged user namespaces and
tracing of child processes. Run from a checkout with InferRSI installed in
the control interpreter. The worker runs in its own virtual environment.
Do not install the worker packages into the control environment.

The [task manifest](profile.json) records the input for this example. Its
[archive checksum](../../tests/e2e/qwen_http/SHA256SUMS) is shared with the
existing [source download](../../docs/benchmarks/engineering-benchmarks.md).
The worker uses the CPU wheel from the PyTorch index. Only this preparation
step needs network access.

```bash
set -eu
example=trace/stream_pool_cpu
inputs=$(mktemp -d)
profile=$example/profile.json
revision=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$profile")
wheel=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["wheel"])' "$profile")
curl -fLsS "https://codeload.github.com/vllm-project/vllm/tar.gz/$revision" -o "$inputs/vllm.tar.gz"
curl -fLsS "https://download-r2.pytorch.org/whl/cpu/${wheel/+/%2B}" -o "$inputs/$wheel"
python - "$profile" "$inputs" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

profile = json.loads(Path(sys.argv[1]).read_bytes())
for name, key in (("vllm.tar.gz", "archive"), (profile["wheel"], "wheel_sha256")):
    if hashlib.sha256((Path(sys.argv[2]) / name).read_bytes()).hexdigest() != profile[key]:
        raise SystemExit(f"Unexpected input {name}")
PY
uv venv --python /usr/bin/python3.12 "$inputs/cpu"
uv pip install --python "$inputs/cpu/bin/python" "$inputs/$wheel" -r "$example/requirements.txt"
```

The scheduling path does not invoke compilation kernels, video preprocessing
or numerical JIT code. To reproduce the reduced CPU environment, replace the
last installation command with the following commands in a fresh environment.

```bash
printf '%s\n' triton numba opencv-python-headless > "$inputs/excluded.txt"
uv pip install --python "$inputs/cpu/bin/python" "$inputs/$wheel" \
  -r "$example/requirements.txt" --excludes "$inputs/excluded.txt"
```

## Run and inspect

```bash
python "$example/replay.py" --profile "$profile" --inputs "$inputs" > "$inputs/report.json"
python -m json.tool "$inputs/report.json"
```

The default input directory is `./inputs`. Each invocation creates a private
temporary pool, working trees and an inert read-only session marker. Only the
JSON report on stdout survives cleanup. Keep it with the manifest. It includes
the actual package versions, interpreter ABI, source identities, audit counters,
per-batch observations, authorized feedback and first violations.
Use a separate temporary parent outside existing pools and sessions. Pass
`--fixture-root <path>` once per existing fixture pool when running alongside
1A. Registration checks their physical ancestry before writing and under lock.

| Exit | S2 | Interpretation |
| --- | --- | --- |
| 0 | `PASS` | Both normal runs drain and every control gives the expected result |
| 1 | `FAIL` | A verified normal run contradicts an invariant |
| 2 | `INCONCLUSIVE` | Evidence, prerequisites, trigger or control results are insufficient |

The first four cases check initial admission into an empty priority queue
with one active slot. With equal priority and arrival time, A has 33 prompt
tokens and B has 17. The approved edit inserts a length comparison before
the request ID tie-break in `Request.__lt__`. The original admits A first
and the candidate admits B first. Different priorities, different arrival
times and equal lengths preserve the original order.

| Control | Expected witness |
| --- | --- |
| `chunk` | A emits nothing during incomplete prefill. The faulty scheduler emits at batch 1, producing `early_output` |
| `shared` | A and B reuse the same full prefix and write distinct suffixes. The faulty cache manager aliases B's write at batch 3, producing `block_alias` |
| `cancel` | B is confirmed aborted and its blocks are released before feedback. The faulty scheduler leaks the late token at batch 1, producing `output_after_cancel` |
| `untriggered` | A short prompt never exercises chunking. The case stays `INCONCLUSIVE` and cannot stand in for the positive chunk test |

## Evidence boundaries

- S0 verifies the archive, patch, location and resulting file, then compares
  the entire package tree. S1 records the decision without pruning. The
  [Manager](../../src/inferrsi/harness/manager/stream_pool/admission.py)
  authorizes one `source_only` registration. The [writer](../../src/inferrsi/harness/records/stream_pool/candidates.py)
  owns `control/candidates/<id>/source.json`, checks root ancestry before
  writing and again under its own lock, and rejects conflicts. The 1A
  journal and lock are never used.
- The [observer](../../src/inferrsi/harness/executor/stream_pool/observer.py)
  launches a fresh network-isolated worker per tree. Only scratch space is
  writable for task files. The launcher freezes the verified [probe](adapter.py)
  and inputs once. Only the model configuration enters the model mount.
  The parent retains the token tape, cancellation plan and expected verdicts.
  Before assigning feedback it reconstructs runner rows from full and incremental
  tables, checking positions, prompts and output cursors against the request
  ledger. Physical block IDs must belong to the initial usable inventory.
  The parent checks termination reasons, final deliveries and retained cursors
  through drain, then verifies cache reset and restoration of the initial capacity.
- A syscall trace follows the worker and descendants, including failed opens.
  Two independent controls exercise a deny-only Unix socket and a read-only
  session copy. Compare `audit.lease_calls` and `audit.denied` with the traced
  lease count. Normal and fault runs must report zero device accesses, lease
  requests and session writes in `audit.events`. The launcher compares snapshots
  on exit and retains available observations in `incomplete_run` on worker
  errors. Incomplete traces or unresolved paths cannot certify isolation.
  These controls cover this reviewed edit
  and frozen probe. The example does not accept arbitrary external patches.
- Each negative tree adds one [fault](patches/) to a separate copy of the
  safe candidate. No fault enters the registration, and an import error or
  timeout cannot substitute for a specific violation. A verified normal failure
  stops the suite and lists the remaining variants in `not_run`.

## Review map

The [scope decision](https://github.com/InferMatrixLab/InferRSI/issues/1491#issuecomment-7846357421)
maps to the source checks above, the offline test suite and the separate Linux
run. The [issue split](https://github.com/InferMatrixLab/InferRSI/issues/1491#issuecomment-7857011074)
leaves service settlement, Final and hardware execution to subsequent decisions.
The [five conditions](https://github.com/InferMatrixLab/InferRSI/issues/1687#issuecomment-7862060170)
are covered by the independent checker, private writer, actual scheduler
transcripts, manifest and this mapping. Attach the real run report separately.

The following tests use only the repository development environment.

```bash
python -m pytest tests/apps/test_stream_pool_host.py tests/harness/test_stream_pool_admission.py \
  tests/repository/test_stream_pool_closure.py tests/repository/test_module_boundaries.py \
  tests/repository/test_target_module_import_gate.py
```
