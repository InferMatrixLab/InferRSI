# MiniMax-H3 nightly — protocol and driver

A frozen measurement protocol plus a nightly driver for optimizing vLLM-Omni
MiniMax-H3 T2VA on four GPUs, gated by two scenarios measured on the same server.

Nothing here has been executed yet. It is written against the contracts in this checkout
(`src/inferrsi/harness/executor/_project.py`, `evaluator/project.py`) and the request
semantics of the frozen `client_bench.py`. The first supervised run must confirm the
integration points listed at the bottom. No workflow runs these files: the four CI lanes
lint and test `src tests tools` only.

## Files

| File | Role |
| --- | --- |
| `protocol/task.md` | The task description handed to the executing agent |
| `protocol/client_bench.py` | Verbatim copy of the request client (sha256 `2d345381…`), unmodified; 1 warmup + 3 timed runs |
| `protocol/h3bench.py` | Server lifecycle, launch-argument whitelist, scenario runners |
| `protocol/measure.py` | Starts one server, measures both scenarios, writes `gate_ratio` |
| `protocol/quality.py` | Starts one server, checks determinism and fidelity, writes `passed` |
| `protocol/quality-policy.json` | Fidelity tiers (`strict` / `parity` / `determinism`) |
| `protocol/reference.example.json` | Shape of the frozen baseline numbers; the real file is produced per machine |
| `protocol/reference/8step_run1.mp4` | Frozen reference video for the fidelity check (produced by the setup script) |
| `setup_reference.sh` | Measures the frozen baseline on this machine from environment variables |
| `nightly.sh` | Lock, per-night threshold, campaign start, agent placeholder |

## Scenarios

| id | request | timed |
| --- | --- | --- |
| `8step` | 1344×768, 209 frames, 8.7 s, 24 fps, 8 steps, seed 1101, `flow_shift=12`, `audio_flow_shift=3` | 1 warmup + 3 |
| `50step` | 1344×768, 124 frames, 5.0 s, 50 steps, `quality=lossless` | 1 warmup + 3 |

`gate_ratio = max(e2e_8step / ref_8step, e2e_50step / ref_50step)`, minimized. One
gain must not come at the other scenario's expense.

## Setup on the CI machine

1. Install this InferRSI checkout and the vllm-omni environment.
2. Check out the frozen baseline: `vllm-omni` main. Record its commit.
3. Measure the reference once, with exclusive access to all four GPUs. Every path comes
   from the environment:

   ```bash
   export H3_PYTHON=/path/to/venv/bin/python
   export H3_MODEL_ROOT=/path/to/MiniMax-H3/snapshot
   export H3_BASELINE_TREE=/path/to/vllm-omni-main
   export H3_PROTOCOL=$PWD/protocol
   bash setup_reference.sh
   ```

   The script refuses to replace an existing `protocol/reference.json` unless `H3_OUT`
   points elsewhere or `H3_FORCE=1`; it writes the numbers, the host and GPU list, the
   baseline commit, and the reference video.
4. Re-measure if the GPU set, driver, or model revision changes. A reference from another
   machine is not a reference.

## Nightly

```bash
export H3_REPO=/path/to/InferRSI H3_PROJECT=/path/to/incumbent/vllm-omni \
       H3_CAMPAIGN_ROOT=/path/to/campaigns H3_PROTOCOL=$PWD/protocol \
       H3_PYTHON=/path/to/venv/bin/python H3_MODEL_ROOT=/path/to/snapshot
bash nightly.sh
```

Threshold: 5 % on the first night, then `(1 − best_ratio × 0.95) × 100` so each night must
improve about 5 % over the incumbent. Adjust `H3_BASE_IMPROVEMENT` / `H3_NIGHTLY_GROWTH`.

The concrete threshold to pass on a given night is the percentage below the frozen
baseline; the driver prints it before starting the session.

## What is measured, and what is not

- Measured: client end-to-end latency from submission to a complete MP4, per scenario,
  median of three runs, one server per measurement.
- Reported but not gated: PSNR/SSIM against the reference video, and the per-run spread.
- Not established by this protocol: hardware qualification, memory headroom on an 80 GB
  card, or that a gain transfers to another GPU set.

## Integration points to confirm on the first run

1. **Placeholder substitution.** This protocol assumes the harness replaces `{python}`.
   If it only replaces `{protocol}` and `{result}`, the launched command must name an
   absolute interpreter instead.
2. **`--warmups 0 --repetitions 1`.** Warmups and the three timed runs happen inside
   `client_bench.py`; the harness therefore records one sample. If a later design wants
   harness-level repetitions, `measure.py` must accept a single-run mode.
3. **Environment passthrough.** `H3_MODEL_ROOT`, `H3_STATE_DIR`, `H3_PYTHON` must reach the
   measurement process. If the harness scrubs the environment, pass them as argv instead.
4. **`reference` argument.** `quality.py` uses `--reference` only when it names an existing
   file; the harness normally passes a baseline directory, so the frozen video in
   `protocol/reference/` is used instead.

## Box (hot-patching) — why it is not used here

`inferrsi.box` can patch a live Python worker and measure without restarting, which would
remove the ~2.5 min server startup per measurement. Its vLLM-Omni adapter
(`src/inferrsi/box/repos/vllm_omni`) already speaks `/v1/videos/sync` with admission drain
and MP4 receipts, but is a **single-stage, single-NPU, pure-eager pilot**: its topology
guard returns `restart_required` for multi-rank, graph capture, or `torch.compile`.
Multi-rank hot-swap is tracked separately (#937 / #863). Until that lands, this protocol
starts a server per measurement; swapping `h3bench.start_server` / `stop_server` for Box
calls is the only change Box would require.
