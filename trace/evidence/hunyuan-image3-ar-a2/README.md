# HunyuanImage-3.0 text-only AR on Ascend A2

[Issue #775](https://github.com/InferMatrixLab/InferRSI/issues/775) measures warm,
offline **stage-0** throughput in generated tokens/s. Four Ascend 910B1 devices
run TP4, BF16, batch eight and 32 greedy tokens per request. Diffusion, image
decoding, service latency and the later December smoke run are outside this record.

**Current R19 qualification — INCONCLUSIVE pending independent review of the
redacted evidence.** Both comparisons satisfy the numerical checks in the author's
offline replay. Neither replay nor repository CI grants campaign acceptance.

| Comparison | Reported median tokens/s | Gain | Three paired gains from reported rates |
|---|---:|---:|---|
| R15 stack → R19 decode graph | 45.15 → 92.60 | +105.10% | +74.78%, +223.05%, +100.91% |
| Stock → R19 stack | 39.77 → 103.35 | +159.86% | +195.46%, +139.20%, +156.41% |

R19 candidate rates ranged from 78.91 to 124.40 tokens/s in the incremental
comparison. Three pairs are descriptive. The stock row already includes all
four changes. Do not add the gains.

## Inspect and replay

- [Protocol and scope](plan/README.md), [revision pins](plan/runs.json) and [implementation links](patch/README.md)
- [Round history and limitations](results/README.md), [trial index](results/trials.jsonl) and [recomputed values](results/summary.json)
- [Versioned archive manifest](results/artifacts.json) and [replay implementation](validator/validate_stage.py)

**Access at submission.** The archive is held offline by the author. The Release
URL in the manifest is reserved for a possible public copy, pending authorization.
Request the matching file from the retention owner. Without access, the trial
index and summary alone cannot establish R19 qualification.

From the repository root, use Python 3.10+ and a clean output path. Set
`ARCHIVE` to the locally retrieved file named in the manifest.

```bash
B=trace/evidence/hunyuan-image3-ar-a2
M="$B/results/artifacts.json"
python tools/evidence/verify_evidence_archive.py "$M" --archive "$ARCHIVE"
python "$B/validator/validate_stage.py" --archive "$ARCHIVE" --output replay-r19
python tools/evidence/verify_evidence_archive.py "$M" --archive "$ARCHIVE" --recomputed replay-r19
```

The last command should report `outputs_match` for 145 attempts. Replay checks
the archive before reading observations, runs only code in this checkout and
never extracts members. The output directory must be new. A successful replay
means the recorded values can be reproduced. Inspect the separate rate, token
and qualification fields before drawing conclusions.
