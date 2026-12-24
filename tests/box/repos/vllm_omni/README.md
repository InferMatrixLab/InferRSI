# Ascend NPU Qualification Pilot for vLLM-Omni Box (#937)

Run and audit the single-NPU eager MiniMax-H3 Base T2VA (`/v1/videos/sync`)
qualification pilot for `inferrsi.box.repos.vllm_omni`.

## Scope and Frozen Baseline

- **Device**: Single exclusive Ascend 910B1 (64 GiB HBM), mapped as one device
  inside an `--init` Docker container under an exclusive reservation.
- **Model**: Offline `MiniMaxAI/MiniMax-H3` (`FL2VA` partition, mounted read-only).
- **Topology & Eager Mode**: Single stage (`stage_id = 0`), `num_gpus = 1`
  (`TP = PP = DP = SP = CFG = 1`), `distributed_executor_backend = "mp"`,
  `--task-type fl2va`, `--enforce-eager`,
  `--diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}'`,
  `--diffusion-attention-backend FLASH_ATTN`.
- **Registered Targets**:
  - On-path DiT denoise target:
    `vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral:minimax_h3_rf_v_to_x0`
  - Same-request off-path zero-witness target:
    `vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral:MiniMaxH3EulerAncestralEta0SchedulerAdapter.step_denoising`
- **Frozen Request (`/v1/videos/sync`)**:
  `width=672`, `height=384`, `aspect_ratio=16:9`, `fps=24`, `num_inference_steps=4`,
  `flow_shift=12.0`, `audio_flow_shift=3.0`, `seed=1101`,
  `extra_params={"task":"t2va","duration":4.0}` (MiniMax-H3 requires
  `duration in [4, 15]`).

## Arms

1. `cold-parent-1` & `cold-parent-2`: Two independent cold starts to derive the
   decoded-media `ParityRule` (RGB24 video frames, float32 PCM audio, timestamps,
   and durations via PyAV). The CUDA acceptance contract of #1138 requires **four**
   independent cold parents, so `--arm` accepts any `cold-parent-N` with `N >= 1`
   and the auditor derives the rule from every cold parent the bundle carries
   (`N*(N-1)/2` cold-to-cold pairs). The auditor's own minimum defaults to **two**
   (`--min-cold-parents`), so the Ascend `#937` archive and every two-parent bundle
   replay unchanged; a CUDA bundle is audited with `--min-cold-parents 4`.
   The floor counts arms, so independence is proven separately from the launch
   identity each cold receipt retains: two arms that ran in the same Box instance
   are one boot serving several requests, and are refused before any rule is
   derived. Independence is never keyed on the media, because independent cold
   starts may legitimately decode to identical bytes.
2. `hot`: Single resident instance executing:
   - unqualified async `POST /v1/videos` refusal (`404`);
   - baseline `/v1/videos/sync` with same-request positive/zero witnesses and
     supplementary `GET /v1/models` zero-hit check;
   - mandatory in-process no-op `install` -> `check` -> `uninstall` -> `check`
     rollback attribution control;
   - visible perturbation (`x0 = xt + sigma_t * v * 1.15`) `install` -> `check`
     -> `reset("state")` -> `uninstall` -> `check`;
   - in-flight `/v1/videos/sync` drain with server-side admission timestamp
     (`X-InferRSI-Box-Admitted-Monotonic`), active concurrent `/v1/videos/sync`
     HTTP `503` probe strictly inside `drain_window`, old-activation completion,
     and post-settle retry under the new activation;
   - recoverable target refusal keeping the service live.
3. `cold-candidate`: Independent cold start with the visible perturbation source
   written over the on-disk target module. Pass `--mount-visible-source` so the runner
   overwrites the module before the server starts and restores the parent bytes
   afterwards; without it the arm fails instead of recording a parent-identical
   `code_hash`.
4. `graph-refusal`: Startup with `enforce_eager=False` fails closed with
   `restart_required` and verified `domain_empty` cleanup.
5. `fault-isolation`: Drain timeout enters permanent `in_doubt` isolation
   (HTTP `503` for new public requests) until verified `reset("respawn")` and
   `domain_empty` cleanup.

## Multi-rank HSDP arms

The single-card topology above is the default. An HSDP arm must declare its mesh
explicitly, because the offline auditor derives every rank's expected
`(shard, replicate)` group from the `hsdp_shard_size` the arm records:

- `--use-hsdp` without `--hsdp-shard-size` is refused at argument parsing. The
  runner would otherwise record `hsdp_shard_size: null`, the auditor would read
  that as 1, and every rank of a correct multi-card bundle would mismatch its own
  reported groups.
- `--hsdp-shard-size` and `--hsdp-replicate-size` together must multiply to
  `--num-gpus`; a product that does not fill the world size is refused at
  argument parsing instead of failing after launch with `restart_required`.
- Each arm records the `topology` block from the `engine_args` the launcher
  actually received, not from the raw flags.
- The auditor rejects an HSDP topology whose recorded `hsdp_replicate_size`
  disagrees with `num_gpus / hsdp_shard_size`; the per-rank group check reads
  only the shard factor. An archive that records no replicate factor is not
  flagged.

Non-HSDP arms and the Ascend defaults are unchanged.

## Four-card U4 campaign (#1139 PR-1b)

The U4 bundle runs the same six arms on four cards instead of one. The runner is
unchanged; only the frozen topology differs.

- **Topology**: one stage (`stage_id = 0`), `device_prefix = "npu"`,
  `num_gpus = 4`, `ulysses_degree = 4`, `ring_degree = 1`, `use_hsdp = false`
  (`hsdp_shard_size` and `hsdp_replicate_size` are both `null`), and
  `offload_mode = "layer"`. Every arm records the same block, and the auditor
  refuses a bundle whose arms disagree on it.
- **`--expected-calls` is per rank.** The auditor validates every participant rank
  against the frozen count first, and only then requires the merged witness
  aggregate to equal that count times the number of participants. U4 runs with
  `--expected-calls 8`: 8 on-path calls on each of the four ranks, 32 merged. A
  merged total of 8 would be a single-rank bundle, not a four-card one.

### Cold-start and hot-switch timing

`audit_pilot_bundle` derives two separate measurements from receipt fields and
refuses the bundle when either side is absent or is not a forward interval:

| Artefact field | Receipt field it is derived from |
| --- | --- |
| `cold_restart_s` | `cold-candidate/evidence.json` -> `startup_s` |
| `hot_switch_s` | `hot/evidence.json` -> `inflight_drain.drain_window`, `settled_monotonic - started_monotonic` |
| `hot_drain_wait_s` | the same window, `leases_drained_monotonic - started_monotonic` |
| `hot_settle_s` | the same window, `settled_monotonic - leases_drained_monotonic` |
| `cold_startup_s_by_arm` | every arm that records a positive finite `evidence.json` -> `startup_s` |
| `cold_startup_spread_s` | `min` / `max` of `cold_startup_s_by_arm` |

The report carries the artefact under `paired_switch_timing`, next to the
`cold_restart_source` and `hot_switch_source` strings naming the fields above,
and `checks["paired_switch_timing"]` is the check. The same artefact is written
into every row of `trials.jsonl` and into `summary.json`.

The check asserts that `startup_s` is a positive finite number, that the drain
window records finite `started_monotonic`, `leases_drained_monotonic` and
`settled_monotonic` marks ordered `started <= leases_drained <= settled`, and
that the resulting interval is positive. A side that fails is emitted as `null`
and refused; no value is substituted from another arm or another measurement.

**The artefact derives no ratio of the two sides.** They do not share a trigger
and neither ends at a request succeeding. `startup_s` is a fresh process from
`Box(lab)` construction to a ready service, so it includes worker start and model
load. The drain window runs from the admission gate closing to the new activation
settling, and it includes waiting for the in-flight lease to drain, so it bounds
the switch from above instead of isolating the switch itself. The artefact says
so in `cold_restart_measures` and `hot_switch_measures` and sets
`recovery_comparison` to `false`. A `cold_restart_s / hot_switch_s` ratio may be
cited for PR-3 only when both arms record the same trigger and the same endpoint,
the first successful probe after that trigger; no receipt records that pair, so
the ratio is not emitted at all.

Read the split and the spread instead of a single sample. `hot_drain_wait_s` and
`hot_settle_s` separate the wait for the in-flight lease from the settle itself,
and `cold_startup_spread_s` shows how far the cold startups of one campaign
spread. No arm stops and restarts a running service, so no cold restart of a live
instance is recorded or claimed.

### What PR-1b gates

The U4 archive is a gate for PR-3 only. It does not block the single-card PR-2,
which stays on the one-card topology described above.

## Usage

Set the image identity before the arms so every receipt records it:

```bash
export INFERRSI_PILOT_IMAGE="dxw/vllm-omni-npu:v0.34.0-recipe@sha256:..."
export INFERRSI_PILOT_IMAGE_ID="$(docker inspect --format '{{.Id}}' "$CONTAINER")"
```

Each arm records an `environment` block (Python, package versions, `vllm`,
`vllm-ascend` and `vllm-omni` checkout revisions, CANN version, image reference
and ID, and the `model_index.json` path and SHA-256).

Inside the container (preserve CANN's `PYTHONPATH` entries for `tbe`):

```bash
python tests/box/repos/vllm_omni/run_omni_npu_pilot.py \
  --arm cold-parent-1 --model "$MODEL" --output "$RUN_DIR/cold-parent-1"

python tests/box/repos/vllm_omni/audit_pilot.py \
  --root "$RUN_DIR" --output "$RUN_DIR/full_audit.json" \
  --results-dir "$RUN_DIR/results" \
  --index-out "$RUN_DIR/receipt_index.json" \
  --archive-id box-vllm-omni-910b1-937-v3 --expected-calls 8
```

`--min-cold-parents` (default `2`) is the floor on how many `cold-parent-N` arms
the bundle must carry; the CUDA contract of #1138 audits with
`--min-cold-parents 4`, and a bundle below the floor is refused with a message
naming how many cold parents it has and how many are required.

Two further cold-parent qualifications run before any rule is derived, so a
bundle that fails one of them never freezes a tolerance. Every cold parent must
record its own Box `instance_id` and no two may share one, and every cold parent
that records a generation request must record the same one as `cold-parent-1`;
each refusal names the arm and the differing input. A bundle in which no cold
parent records a request replays unchanged only at the legacy floor of `2`;
`--min-cold-parents` above `2` is a new CUDA calibration and requires every cold
parent to record a non-empty request, so its pairs can be shown to come from one
frozen input. A parent whose recorded `code_hash` is not the hot arm's
`parent_code_hash` is refused on its own row in `trials.jsonl`, not only in the
bundle verdict.

`receipt_index.json` lists every bundle file with its size and SHA-256 plus each
arm's target, code hash, media digest, and environment, using paths relative to
the run directory so the index can be shared without host paths. It covers every
member except `full_audit.json` and the index itself, whose digest is recorded
by the archive manifest.

`--results-dir` writes `trials.jsonl` and `summary.json` from the receipts alone
in the shape `tools/evidence/verify_evidence_archive.py --recomputed` compares, so a
reviewer can replay the archive and reproduce both files. `--expected-calls`
freezes the on-path witness count instead of deriving it from the arm under test.
The index is written after those files in one invocation; a later replay that
rewrites them leaves a stale digest, so rebuild the index before packaging and
republishing the archive.
