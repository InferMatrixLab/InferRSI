# Qwen3-32B paired serving replays on Ascend A2

**Exploratory, review only.** The latency objectives remained unmet. This
[Case Trace](case_trace.json) reconstructs eight selected comparisons from
separate reservations. [Issue #1905](https://github.com/InferMatrixLab/InferRSI/issues/1905)
records the runtime revisions and the limits of this retrospective review.
Each local InferRSI evaluation returned **FAIL**. Independent acceptance
remains **INCONCLUSIVE** because the public record lacks the private inputs,
local code overlays and target thresholds.

![Controls and candidates for three latency metrics over eight comparisons](latency.svg)

## How to read the curve

Each cell gives the paired control → candidate in milliseconds. For each
metric, take the median of the three replay means. The means are available
in each metric's `extensions.run_means_ms`. Each comparison reruns its own
control on the same devices as its candidate. Compare observations
within each row. Each segment joins only the two arms of one reservation.

| Pair | Control → candidate | TTFT | TPOT | E2E |
| --- | --- | ---: | ---: | ---: |
| 1 | initial → packprior | 1,940.720 → 1,692.214 | 113.138 → 110.550 | 31,469.171 → 30,539.495 |
| 2 | packprior → causal | 1,683.437 → 847.312 | 111.454 → 82.726 | 30,773.204 → 22,440.196 |
| 3 | causal → swift | 854.081 → 846.633 | 83.150 → 61.811 | 22,555.202 → 16,978.979 |
| 4 | swift → bands | 838.358 → 612.271 | 61.562 → 53.704 | 16,906.097 → 14,621.043 |
| 5 | bands → joint | 607.791 → 579.217 | 53.927 → 51.135 | 14,678.561 → 13,925.508 |
| 6 | joint → light | 581.157 → 558.394 | 50.991 → 50.025 | 13,887.313 → 13,613.868 |
| 7 | joint → blend | 578.509 → 540.527 | 51.049 → 48.212 | 13,902.191 → 13,123.892 |
| 8 | blend → edge | 545.186 → 541.589 | 47.867 → 44.412 | 13,031.742 → 12,131.065 |

Pairs 6 and 7 each reran **joint**. The E2E change in pair 6 fell short
of the local selection criterion, so **light** did not become the control
for **blend**. Pair 8 reran **blend** on the same devices as **edge**.
TTFT, TPOT and E2E still missed their targets. Compare each candidate
with its own control only.

The largest change in first-token time occurred in pair 2. In pair 3 the
first-token times were close while the intervals between output tokens
changed substantially. Each selection combined code and configuration
changes, so these observations cannot isolate a single operator's effect.

## What changed

1. **packprior** packed prefill into one forward pass and preserved the
   logical attention boundaries of the deterministic reference.
2. **causal** overlapped projection and reduction work across row groups.
   Each single-query decode already had a bounded visible key range.
3. **swift** proposed two positions with
   [DFlash](https://huggingface.co/AICP-Labs/qwen3-32b-dflash-en-zh).
   The target verified each position against its own causal prefix.
4. **bands** combined batch-dependent draft widths, local draft argmax,
   staged feed-forward work and earlier return of completed prefill batches.
5. **joint** allocated draft positions using recent acceptance per request
   and changed the prefill projection segments.
6. **light** used recent batch progress to decide how many draft positions
   to verify, with room for up to five proposals per request.
7. **blend** combined the feedback policy with a shorter draft of up to
   three positions. Both feedback candidates kept their running batch
   statistics across the three replays of one service instance.
8. **edge** grouped up to four verification queries, kept page boundaries
   separate and used measured graph costs to budget draft positions.
   Both arms retained batch statistics across the three replays.

All eight pairs changed a local overlay and serving settings. The InferRSI
revisions in the issue identify the measurement framework. No control or
candidate result can be attributed to a change of framework revision alone.

| Pair | Sequence cap | Batch token budget | Main recipe changes | Peak requests in flight, control → candidate |
| --- | ---: | ---: | --- | --- |
| 1 | 80 | 4,096 | Replaced repeated prefill boundaries with packed scheduling | 98 → 98 |
| 2 | 80 → 76 | 4,096 | Added 1,536-row overlap, single-query masking changes, 22 GiB KV budget and explicit graph sizes | 97–98 → 85 |
| 3 | 76 → 72 | 4,096 | Added the draft model, per-position verification and phase-specific projections | 85 → 79–80 |
| 4 | 72 | 4,096 → 3,072 | Set split points at 896 and 1,920 rows, proposed 3/2/1 positions at batch boundaries 24/44, expanded decode graph sizes and set a 128 MiB communication buffer | 79 → 71 |
| 5 | 72 | 3,072 | Ranked proposals by request and split projections at 512 and 1,792 rows | 71–72 → 66–67 |
| 6 | 72 | 3,072 → 5,376 | Used batch feedback and up to five draft positions | 66–67 → 64–65 |
| 7 | 72 | 3,072 → 5,376 | Combined batch feedback with a three-position cap | 66–67 → 60–62 |
| 8 | 72 | 5,376 | Grouped queries within pages and updated the verification budget | 57–60 → 54–58 |

Peak ranges span the three replays. The client counted open streams from
send time to completion, including requests queued outside the execution
batch. These counts cannot establish device saturation.

## Screening decisions outside the curve

The following screens cover the original four selections. The table keeps
their equality failures visible. Only the subsequent paired replays enter
the chart. Names are local recipe labels.

| Selection | Matched every sequence | Mismatched output, shown as exact sequences out of 253 |
| --- | --- | --- |
| packprior | packcombo, packfocus, packnz, packnzfocus, packprior | — |
| causal | causal, hybrid, parallel, tiled, wave | heads (7) |
| swift | bridge, dual, flatcmb, flatflash, joined, swift | cmb (46), red (76), verifyq (40) |
| bands | adapt, balanced, bands, blend, paced, prompt, relay, rotary, single, stagger, stair | — |
| No new selection | guided, leading, responsive, window | — |

## Measurement and gaps

Each arm ran the same open-loop synthetic schedule three times on four
Ascend 910B1 devices with TP4, BF16, deterministic greedy decoding and
prefix caching disabled. Each replay contained 253 requests, averaging
2.21 requests/s, with 2,555 input tokens and 262 output tokens per request.
Warmups and arithmetic checks were excluded. TTFT ends at the first streamed
token. TPOT divides the first-to-last token interval by 261. E2E ends at
stream completion.

All 759 sequences per arm matched the fixed token reference in the author's
checks. This applies only to the frozen inputs. Single-run timings, private
targets, identifiers, raw requests, generated sequences and host logs are
omitted. The public data supports recomputing the aggregates.
No independent split, retrieval history, time profile or public verdict is
inferred. An adopted search step identifies a retained configuration.

## Inspect offline

Run `python -m tools.evidence.trace_view --output runs/qwen3-a2-review`
from the checkout root with a fresh output directory. Open `index.html`
and select **Qwen3-32B on Ascend A2 · paired serving replays**. The Search
Path shows the selected changes. Review links each attempt to its paired
control through `extensions.control_id`.
