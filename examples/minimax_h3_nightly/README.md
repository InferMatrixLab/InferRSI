# MiniMax-H3 nightly — a scaffold, not one workload

A measurement protocol and a nightly driver for optimizing vLLM-Omni MiniMax-H3 T2VA on
four GPUs. The scaffold is generic over the H3 workload: scenarios, request parameters and
launch flags all live in `protocol/workload.json`, so another H3 variant changes config,
not code. The configuration shipped here is one instance and its numbers are not portable.

Nothing here has been executed yet. It is written against the contracts in this checkout
(`src/inferrsi/harness/executor/_project.py`, `evaluator/project.py`) and the request
semantics of `client_bench.py`. The first supervised run must confirm the integration
points listed at the bottom. No workflow runs these files: the four CI lanes lint and test
`src tests tools` only, and this example adds no tests on purpose.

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
(`state.json`, normalized the same way); before any accepted night they are `1.0` and the
metric reduces to `max_i(r_i)`. A stored cap above `1.0` is clamped to `1.0`: an
incumbent slower than the reference carries no constraint, and dividing by it would soften
the gate. Caps must be finite numbers; booleans and `NaN` are rejected.

A scenario above its cap is a rejection, not a ratio. Because the harness compares one
number, such a candidate adds a fixed penalty of `1000.0` to `gate_ratio`, so no gain in
another scenario can buy the regression back and the 5 % gate cannot pass. The result
records the offending scenarios under `violations`.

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
   elsewhere or `H3_FORCE=1`. It writes the per-scenario numbers, host, GPU list, baseline
   commit, workload fingerprint and model digest, copies one reference video per scenario,
   and registers those videos in `quality-policy.json`.
4. Re-measure if the GPU set, driver or model revision changes. `measure.py` checks the
   recorded host, GPU list, workload fingerprint and model digest before it starts a
   gated server, so a reference copied from another machine or model is rejected instead
   of used.

## Nightly

```bash
export H3_PROJECT=/path/to/incumbent/vllm-omni \
       H3_CAMPAIGN_ROOT=/path/to/campaigns H3_PROTOCOL=$PWD/protocol \
       H3_PYTHON=/path/to/venv/bin/python H3_MODEL_ROOT=/path/to/snapshot \
       H3_INCLUDE=vllm_omni
bash nightly.sh
```

`H3_INCLUDE` lists the paths inside `H3_PROJECT` that the session freezes (space
separated). For a vllm-omni checkout the package directory is `vllm_omni`; the value copied
from a generic project-session example (`src/inferrsi`) does not exist there. Only the
included paths are frozen and measured: an edit to `csrc/`, `setup.py` or a requirements
file is outside the measured tree and registers as no change.

The driver takes an exclusive lock, derives caps from `state.json`, and starts one project
session with `--min-improvement-pct 5` (configurable). After an accepted night, record the
accepted normalized values in `state.json` so tomorrow's caps tighten.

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

The absolute caps in `state.json` are a separate guard against one scenario regressing, and
they assume this machine stays close to the reference measurement.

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
