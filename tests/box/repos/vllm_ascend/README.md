# Replay the Box Ascend device checks

Run these functional checks from a committed InferRSI checkout on a Linux Ascend
host with the host driver, Docker, `npu-smi`, and Python with the `tarfile` data
filter (Python 3.12 or a patched older Python). Load the pinned vLLM-Ascend image
listed in [replay.py](launchers/replay.py) before running. Supply an offline
Qwen3-0.6B snapshot at the revision recorded there, the same 148-shard HY4-Flash
FP8 snapshot for the four-card profiles, and the physical card IDs assigned to
your run. The launcher verifies the Qwen file hashes and the HY4 index, shard
headers, extents, and sidecars. HY4 tensor payload bytes are not checksum verified.

```bash
tests/box/repos/vllm_ascend/run.sh --list

tests/box/repos/vllm_ascend/run.sh all \
  --qwen-model "$QWEN_MODEL" --single-card "$SINGLE_CARD" \
  --hy4-model "$HY4_MODEL" --tp-cards "$TP_CARD_0" "$TP_CARD_1" "$TP_CARD_2" "$TP_CARD_3" \
  --output "$REPLAY_OUTPUT"

tests/box/repos/vllm_ascend/run.sh all --audit --output "$REPLAY_OUTPUT"
```

For one profile, use its name in place of `all` and pass only the model and
cards it uses. `--arm` selects one arm within a profile. Run the corresponding
`hot` arm first in the same output directory. This produces the reference
receipt, and the cold candidate uses the candidate source it generated. The
cold parent and candidate each start a separate native service in a separate
container. The ACLGraph cold parent can run directly without a Triton result.
Use a fresh output directory for different inputs or a different revision.

| Profile | Arms | Main checks |
| --- | --- | --- |
| `legacy` | 9 | Hot and cold parity, zero witness, config variants, graph refusal, fault recovery, and both first-activation failures |
| `native-single` | 3 | Concurrent SSE and drain, response generation binding, timeout isolation, and independent cold token and text parity |
| `native-tp4` | 3 | DP1/TP4/EP4 Eager worker edits, EngineCore role refusal, one-rank timeout, recovery, and independent cold parity |
| `aclgraph` | 4 | DP1/TP4/EP4 `FULL_DECODE_ONLY`, selected capture and replay, rollback, independent cold parity, and three allocator cycles |
| `triton-eager` | 3 | DP1/TP4/EP4 Eager compile/cache witnesses, sparse per-rank routing, rollback, and independent cold parity |
| `triton-full` | 3 | DP1/TP4/EP4 `FULL_DECODE_ONLY` compilation and replay, rollback, independent cold parity, and six allocator cycles |

Only use cards assigned to the run. For a shared scheduler or cooperating
launchers, pass their common device lock path prefix as `--lock-prefix`. The
launcher waits for idle cards, watches for contention, and stops only the
container it created. It uses `sudo -n npu-smi` for read-only device observations
by default. Use `--direct-npu-smi` when the current user can query the devices.

Each arm records the source revision, image identity, input-manifest digest,
validator receipt, container exit and removal, process-domain cleanup, and
initial and settled HBM readings. The audit rebuilds `evidence-index.json` for
the full matrix, including per-arm receipt SHA-256 digests. The index records
the source revision and rejects a selection made from multiple revisions. Each
Triton receipt must also identify the Eager or FULL profile it actually ran. The
legacy output retains the activation fault fixtures from the run's Git checkout
for the offline audit. Concurrent SSE observations cover admission and activation
isolation. Cold-output parity uses quiet requests. Normalize private connection
details and runtime identifiers before sharing raw observations, following the
[repository privacy rules](../../../../docs/privacy-security.md).
