# MiniMax-H3 nightly — a scaffold, not one workload

A measurement protocol and a nightly driver for optimizing vLLM-Omni MiniMax-H3 T2VA on
four GPUs. The scaffold is generic over the H3 workload: scenarios, request parameters and
launch flags all live in `protocol/workload.json`, so another H3 variant changes config,
not code. The configuration shipped here is one instance and its numbers are not portable.

Nothing here has been executed on four GPUs. It is written against the contracts in this
checkout (`src/inferrsi/harness/executor/_project.py`, `evaluator/project.py`) and the
request semantics of `client_bench.py`. An earlier revision of the chain was validated by
a 1-GPU wiring smoke (server health, client runs, reference write); that proves the wiring,
not a four-card baseline, and predates the current measurement and provenance rules. The
first supervised four-GPU run must confirm the integration points listed at the bottom.
`tests/examples/test_minimax_h3_nightly_protocol.py` covers the CPU paths: result parsing,
the cap decision, provenance, quality, the real project freeze on CPU, and two stub nights
of the driver. `full-check` and the nightly lane run the whole suite; the draft and merge
lanes run only `tests/repository/test_smoke.py` and `tests/contracts/test_claim.py`. No lane
runs the GPU protocol.

## Files

| File | Role |
| --- | --- |
| `protocol/workload.json` | The only place a workload instance is defined: request parameters, scenario list, serve defaults |
| `protocol/task.md` | The task description handed to the executing agent |
| `protocol/client_bench.py` | Request client, adapted from the reference script; every request field is a CLI flag |
| `protocol/h3bench.py` | Server lifecycle, launch-argument whitelist, scenario runners |
| `protocol/measure.py` | One server, every scenario in `workload.json`, one gating ratio |
| `protocol/quality.py` | One server, determinism plus fidelity against a retained video |
| `protocol/quality-policy.json` | Fidelity tiers and the retained video per scenario |
| `protocol/reference.example.json` | Shape of the frozen baseline; the real file is produced per machine |
| `setup_reference.sh` | Measures the frozen baseline on this machine from environment variables |
| `nightly.sh` | Lock, per-night threshold and caps, campaign start, agent placeholder |

## The gate

For each scenario `i` in `workload.json`, with `r_i = e2e_i / reference_i`:

```
gate_ratio = max_i(r_i / cap_i)      minimize
```

Each scenario is judged against its own incumbent cap, so the worst scenario decides and
one shape cannot regress while another improves. Caps come from the last accepted result
(`state.json`, normalized the same way). Before any accepted night they are `1.0`, which
makes the reference itself the limit: a scenario slower than the reference is rejected.
A stored cap above `1.0` is clamped to `1.0` so a slower incumbent cannot loosen the gate.
Caps must be finite numbers; booleans and `NaN` are rejected.

Caps only tighten. Tonight's cap for a scenario is the smaller of the accepted value in
`state.json` and the last issued cap, so editing the state file can lower a cap but never
raise one. Each night writes its caps into its own copy of the protocol
(`$H3_CAMPAIGN_ROOT/protocol-<stamp>/caps.json`) and the measurement command names
`{protocol}`, which the harness freezes per session. A session that started earlier keeps
reading the caps it froze, even after a later night runs.

A scenario above its cap is an eligibility decision, not a ratio. The measurement writes
`status: "candidate_failure"` with the offending scenarios under `violations` and
`reason: "cap_exceeded_..."`, while `gate_ratio` keeps its unpenalized value for the record.
The harness then applies the decision per side: a candidate is a FAIL, and a baseline that
is itself past its cap is reported as incomparable (INCONCLUSIVE) instead of being compared.
No score penalty is added, so an over-cap incumbent cannot turn a 0.1 % gain into a pass.

A nightly must lower `gate_ratio` by the configured percentage, so both the worst scenario
and the ladder have to improve together. The fidelity gate runs every scenario listed in
`workload.json`, not only the first one.

## Setup on the target machine

1. Install this InferRSI checkout and the vllm-omni environment.
2. Check out the frozen baseline and record its commit.
3. Measure the reference once, with exclusive access to all four GPUs. Every path comes
   from the environment:

   ```bash
   export H3_PYTHON=/path/to/venv/bin/python
   export H3_MODEL_ROOT=/path/to/MiniMax-H3/snapshot
   export H3_BASELINE_TREE=/path/to/vllm-omni-main
   export H3_PROTOCOL=$PWD/protocol
   bash setup_reference.sh
   ```

   The script refuses to replace an existing `reference.json` unless `H3_OUT` points
   elsewhere or `H3_FORCE=1`. It writes the per-scenario numbers, host, baseline commit,
   workload fingerprint, model revision and the leased GPU UUIDs, copies one reference
   video per scenario, and registers those videos in `quality-policy.json`.
4. Re-measure if the GPU set, driver or model revision changes. `measure.py` checks the
   recorded host, GPU UUIDs, workload fingerprint and model revision before it starts a
   gated server, so a reference copied from another machine or model is rejected instead
   of used. Produce the reference and the nightly measurements under the same
   `CUDA_VISIBLE_DEVICES` lease: unset records every card on the host, while a subset
   records only that subset.

   The model revision hashes the resolved content of every file under `H3_MODEL_ROOT`
   (`.../snapshots/<commit>:<digest>`, or `model-tree:<digest>` for another layout). Links
   are followed, so changing a blob's bytes under an unchanged name changes the revision,
   and a deleted target fails the check. A full read of a multi-gigabyte model costs tens of
   seconds on local storage; the page cache makes repeated checks cheaper. Point
   `H3_MODEL_ROOT` at the snapshot itself, not at a parent directory.

## Nightly

```bash
export H3_PROJECT=/path/to/incumbent/vllm-omni \
       H3_CAMPAIGN_ROOT=/path/to/campaigns H3_PROTOCOL=$PWD/protocol \
       H3_PYTHON=/path/to/venv/bin/python H3_MODEL_ROOT=/path/to/snapshot \
       H3_TARGET_REVIEW=/path/to/review.json H3_DEVICE_SCOPE="4xH100 NVLink" \
       H3_INTAKE=/path/to/intake.json H3_REFERENCE_GUARD=/path/to/guard.json \
       H3_INCLUDE=vllm_omni
bash nightly.sh
```

`H3_INCLUDE` lists the paths inside `H3_PROJECT` that the session freezes (space
separated). For a vllm-omni checkout the package directory is `vllm_omni`; the value copied
from a generic project-session example (`src/inferrsi`) does not exist there. Only the
included paths are frozen and measured: an edit to `csrc/`, `setup.py` or a requirements
file is outside the measured tree and registers as no change.

`H3_TARGET_REVIEW`, `H3_DEVICE_SCOPE`, `H3_INTAKE` and `H3_REFERENCE_GUARD` are required
to start a session on current `main`: the CLI refuses a project campaign without an approved
intake record, the default `reference_then_candidate` comparison needs an approved reference
guard, and the freeze (#699) compares the requested gain with recorded calibration before it
creates a campaign. The guard is a small JSON object; for example
`{"max_age_seconds": 90000}` refreshes the reference when it is older than a day.

Because the driver now adds tonight's `caps.json` to the protocol, a review prepared from
the source protocol no longer matches. The driver therefore runs in two steps:

1. Run `bash nightly.sh` without `H3_TARGET_REVIEW`. It stages
   `$H3_CAMPAIGN_ROOT/protocol-<stamp>/` with `caps.json` and prints the path and the
   `H3_STAMP` to reuse.
2. Calibrate that staged directory, write the goal declaration and calibration record, then
   re-run with `H3_TARGET_REVIEW=<review.json>` and the same `H3_STAMP`. The freeze checks
   the review against the staged files, including `caps.json`.

The review binds the baseline snapshot, the protocol files, the launcher and the sampling
counts. Because those change whenever `H3_PROJECT` changes, the review is regenerated after
every accepted night. The scaffold does not produce one: the calibration records measured
baseline samples and a defensible attainable value, which is an operator decision. If
`state.json` changes between staging and the start, the driver refuses and asks for a new
stage, because the caps would no longer match the reviewed files. Approve the intake once
with `session start project --prepare-intake` and `task intake answer`, then pass the
approved record as `H3_INTAKE`.

`tests/examples/test_minimax_h3_nightly_protocol.py` stages the protocol, builds a review
against it, and runs the real freeze on CPU, so the wiring is checked without a GPU.

The driver takes an exclusive lock, stages the protocol for this night with tonight's caps,
and starts one project session with `--min-improvement-pct 5` (configurable) once a review
for that staged protocol is supplied. After an accepted night, record the accepted
normalized values in `state.json`; the next night takes the smaller of that value and the
last issued cap, so a cap can tighten but never loosen.

## How the session baseline is taken

Verified in `src/inferrsi/harness/executor/_ordinary.py`: the baseline is a retained copy
of the **working tree** of `H3_PROJECT` at session start, restricted to `H3_INCLUDE`. It is
a file snapshot, not a git object; a clean checkout at HEAD and an uncommitted tree are
both accepted as they are.

Two consequences:

- The harness already compares the candidate against the incumbent measured in the same
  session, so `--min-improvement-pct` is "5 % better than last night" without extra work.
- An accepted change must still be present in `H3_PROJECT` when the next session starts
  (left in the tree or committed). Reverting it reverts the ladder.

The per-scenario caps in `state.json` are a hard eligibility limit against one scenario
regressing. A measurement past its cap cannot support a comparison at all, so a night whose
incumbent is already past a cap reports an incomparable baseline instead of a verdict; that
points at environment drift or a stale cap, not at the candidate.

## What is measured, and what is not

- Measured: client end-to-end latency from submission to a complete MP4, per scenario,
  median of three runs, one server per measurement.
- Gated: PSNR/SSIM against the retained video and same-seed determinism, for every
  scenario; the session rejects a candidate when `passed` is false.
- Reported only: the per-run spread.
- Not established by this protocol: hardware qualification, memory headroom on an 80 GB
  card, or that a gain transfers to another GPU set.

## Integration points to confirm on the first run

1. **Placeholder substitution.** This protocol assumes the harness replaces `{python}`.
   If it only replaces `{protocol}` and `{result}`, name an absolute interpreter instead.
2. **`--warmups 0 --repetitions 1`.** Warmups and the three timed runs happen inside
   `client_bench.py`; the harness therefore records one sample.
3. **Environment passthrough.** `H3_MODEL_ROOT`, `H3_STATE_DIR`, `H3_PYTHON` must reach the
   measurement process. If the harness scrubs the environment, pass them as argv instead.
4. **`reference` argument.** `quality.py` uses `--reference` only when it names an existing
   file, and only if the workload has one scenario; with several scenarios a single file
   cannot cover them, so the retained per-scenario videos are used and the harness
   normally passes a baseline directory.

## Box (hot-patching) — why it is not used here

`inferrsi.box` can patch a live Python worker and measure without restarting, which would
remove the server startup per measurement. Its vLLM-Omni adapter
(`src/inferrsi/box/repos/vllm_omni`) already speaks `/v1/videos/sync` with admission drain
and MP4 receipts, but is a single-stage, single-NPU, pure-eager pilot: its topology guard
returns `restart_required` for multi-rank, graph capture or `torch.compile`. Multi-rank
hot-swap is tracked separately (#937 / #863). Until that lands this protocol starts a
server per measurement; swapping `h3bench.start_server` / `stop_server` for Box calls is
the only change Box would require.
