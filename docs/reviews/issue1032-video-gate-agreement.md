# When video screens and aggregate scores disagree

[Issue 1032](https://github.com/InferMatrixLab/InferRSI/issues/1032) ·
[Paired pilot](https://github.com/InferMatrixLab/InferRSI/issues/1032#issuecomment-7764377250) ·
[Review questions](https://github.com/InferMatrixLab/InferRSI/issues/1032#issuecomment-7756578539)

**INCONCLUSIVE for acceptance.** A passing aggregate alone cannot clear a local
defect. Conversely, a lower sharpness ratio alone cannot distinguish blur from a
contrast change. Keep the original decisions visible and investigate disagreement
before changing the online policy.

## Three candidates, one five-prompt target

The MiniMax H3 pilot varied only denoising steps against a 50-step baseline.
It used one seed, 107 frames per request, and a deliberately small selection
covering eight of sixteen dimensions. Independent CPU scoring continued after
each simulated rejection. The [screen](https://github.com/InferMatrixLab/InferRSI/blob/b648b8aaaa3e044cd35a70e8f9dedc71f50d0fac/src/inferrsi/benchmark/validators/video_rules.py)
and [aggregate](https://github.com/InferMatrixLab/InferRSI/blob/b648b8aaaa3e044cd35a70e8f9dedc71f50d0fac/src/inferrsi/benchmark/validators/vbench.py)
came from the same revision of [PR 1269](https://github.com/InferMatrixLab/InferRSI/pull/1269).
CPU redecoding matched the archived metrics and decisions on 1,712 frame
pairs, including one separate identical-output control.

| Steps | Flagged videos | Screen route | Relative aggregate loss | Within pilot tolerance | Screening (s) | CPU scoring (s) |
|---|---:|---|---:|---|---:|---:|
| 45 | 1/5 | Reject | −0.639% | Yes | 98.9 | 257.6 |
| 35 | 3/5 | Reject | −1.327% | Yes | 99.2 | 227.7 |
| 25 | 3/5 | Reject | +0.728% | Yes | 98.9 | 240.6 |

Loss is 100 × (baseline − candidate) / baseline. Negative means improvement.
All three candidates disagreed with the aggregate at the same 1% tolerance.
The seven flagged videos are correlated observations within those candidates.
The eight remaining pairs individually needed scoring. No candidate took the
pixel shortcut or reached fallback in the simulated online route. The control
is excluded. No reference-failing candidate was present, so this experiment
cannot estimate false acceptance. The baseline score took 252.8 seconds once
for three candidates. Screening times sum all five requests, including work
after the simulated stop. Stages overlapped, so these times do not measure
wall-clock savings.

## Which evidence differs?

| Request | Screen signal | Flagged frames at 45 / 35 / 25 steps | Dimensions scored for that request |
|---|---|---|---|
| Corgi | Sharpness ratio | 13 / 50 / 84 | Aesthetic quality, imaging quality, overall consistency |
| Shanghai waterfront | Sharpness ratio | 0 / 74 / 69 | Temporal style |
| Shark | Spatial RGB distance | 0 / 30 / 107 | Aesthetic quality, imaging quality, overall consistency |

The screen rejects on a single frame below the pilot sharpness ratio of 0.80
or above a spatial RGB distance of 0.10. The former uses Laplacian variance.
The latter takes the worst channel in the worst quadrant. In all 137 flagged
shark frames, a channel mean difference alone exceeded 25.5 out of 255,
enough to cross the distance threshold. Lighting and layout can both contribute.

The waterfront had no imaging-quality measurement. At 35 steps its temporal
style score increased from 0.16815 to 0.20587. Holding the other dimensions
fixed, that accounts for 1.284 percentage points of the 1.327% relative gain.
The aggregate did not test the screen's blur hypothesis on that request.
One blinded viewer reported no blur on any of the five sharpness alerts but saw blur
in two unflagged clips. This small, overlapping sample cannot calibrate a threshold.

## Can the aggregate miss a known defect?

Change just one baseline clip, retaining the other four. Use lossless x264
re-encoding of the filtered YUV420p video. Recompute each affected dimension
over **all** applicable clips, then aggregate with the unchanged dimensions.
An unfiltered round trip preserved every decoded RGB value. In single-frame
tests all other 106 frames matched. These are synthetic controls.

| Perturbation | Lamp, scored only for flickering | Corgi, scored on three dimensions |
|---|---:|---:|
| Gaussian blur throughout (`gblur=sigma=4:steps=3`) | −0.700% loss | +2.159% loss |
| Replace frame 53 (zero-based) with black | +0.369% loss | +0.064% loss |

The same blur operation fell on opposite sides of the tolerance. Even an
entirely black lamp clip improved the aggregate by 1.360% because its
flickering score reached 1.0. A single black frame evaded the whole-video
black check and was caught by the frame proxies. Lowering luminance contrast
to 80% without spatial filtering also triggered all 107 sharpness flags.
Relaxing the proxies unconditionally would remove useful protection.

## What a smaller target changes

At 25 steps, measured loss was 1.460%, 1.288% and 0.728% on the one-request
anchor, three-request prefix and five-request target respectively. Offline,
two of ten three-request subsets exceeded the tolerance. The other two
candidates had no flips. Subsets overlap, and the active dimensions change.

As a sensitivity check, the three flagged requests at 25 steps alone lose
1.494%. Add the **same baseline elephant clip to both sides**. Its three new
dimensions have zero paired change, yet loss falls to 0.880%. Renormalizing
the quality weights reduces each original quality dimension's weight from
0.400 to 0.178 and changes the baseline denominator. This counterfactual
isolates a weighting effect. It cannot justify early acceptance.

Use the [offline comparison](../guides/video-quality.md#compare-video-screens-with-independent-scores)
on separate frozen cohorts. Before estimating risk, specify a tolerable
error rate, collect independent positive and negative candidates, and hold
out calibration data. Pair every shortcut with a complete reference and
measure actual time by route. A larger fixed target, pre-encoding checks,
same-device scoring and managed Harness verification remain outstanding.

## A pixel pass can miss temporal flicker

A second synthetic control tests the other direction of disagreement.
Take the same five baseline files and alter only the lamp clip. On decoded
YUV420p, add six luma levels on even frames and subtract six on odd frames
using FFmpeg's `lutyuv` filter. Encode the filtered video with lossless x264
(`-crf 0`). A no-filter round trip produced identical decoded RGB on all
107 frames. The scoring target is video only.

| Evidence | Original | Alternating luma |
|---|---:|---:|
| Temporal flickering score | 0.972015 | 0.934804 |
| Five-prompt aggregate | 0.807220 | 0.792619 |
| Relative loss | — | 1.809% |

All 535 frame pairs passed the original screen. On the modified clip the
minimum PSNR was 31.24 dB, minimum SSIM 0.9645, minimum sharpness ratio
0.9945 and maximum appearance distance 0.02743. Each frame stays close to
its reference, but the sign of the brightness change alternates. Adjacent
frames differ more, which the flickering metric measures. Recomputing all
eight dimensions independently on both sides reproduced the original
baseline and rejected this synthetic candidate at the pilot tolerance.

This single constructed example disproves a guarantee of aggregate
agreement. It cannot estimate the error rate on model candidates. For a
comparison study use `--require-vbench always` to collect the reference for
pixel matches. New gates protocols default to `--require-vbench final`
so search can skip scoring while final independently scores the target.
A hard rejection still needs independent
collection to establish a reference label.

## Cost of the decoded screen

Baseline self-checks reuse a single decode for the same path. They still
measure reference sharpness and black frames. The paired path keeps float64
squared differences and uses exact uint16 RGB sums and slices for the same
four histogram regions. No frame is sampled out.

| Windows CPU stage | Before (s) | After (s) | Frame pairs |
|---|---:|---:|---:|
| Five baseline self-checks | 249.85 | 18.14 | 535 |
| Fifteen candidate pairs and one A/A | 797.87 | 706.91 | 1,712 |

The decoded frame reports and decisions matched exactly, also on 952
synthetic frame pairs. Timings are one call per input and version with
dependencies loaded, from RGB decoding through metric computation.
The paired runs alternated order. The optimized self-checks ran separately.
CPU load was not isolated. These timings exclude generation, VBench,
worker startup and receipt handling. They cannot establish session speedup.

## Built-in scorer on CPU

On 2026-12-23, revision `129f55e89e426f0646f15b1d3465364270b275fa` ran
`video-quality` with `--quality-mode gates --generation-mode per_side
--require-vbench final`. That revision required an explicit flag to force
final scoring. This run predates the change to the preparation default.

The CPU adapter took 32 frames from each of five retained four-step H3 clips
(seed 1231), applied 3 × 3 average pooling with stride 3, then rounded to nearest
for the baseline and down for the candidate. It observed float32 RGB before
encoding lossless 448 × 256 video at 24 fps. All five pairs had different
media hashes. The minimum PSNR was 51.8155 dB and minimum SSIM was 0.996963
over 160 frame pairs. Both phases cleared the 30 dB and 0.95 thresholds.

| Phase | Built-in VBench | Baseline | Candidate | Relative loss | Decision |
|---|---|---:|---:|---:|---|
| Search | Skipped | — | — | Unmeasured | Pixel PASS |
| Final | All 8 selected dimensions | 0.7919934262 | 0.7917360310 | 0.032500% | PASS at 1% |

An initial probe stopped because optional CUDA bindings tried to launch
`ldconfig`. The successful run used an isolated environment without those
bindings and kept the offline worker restrictions enabled.

Final validation regenerated the candidate and reused the baseline media.
Both workers used the frozen AIS Bench VBench source and local weights. Their
device records matched the CPU generation records and the before/after
probes. Offline assessment reproduced both decisions. Changing the scoring
device in a receipt copy failed context validation and made the replay
inconclusive. The original still passed.

The frozen target SHA-256 was
`8ca8593f8ae4c0412e5c619ad547382763b95840fff8ab49d5c9053d3c8c7c33`.
This exercise covers CPU postprocessing and scoring. H3 inference on NPU,
audio, the full 16-dimension suite and performance acceptance remain untested
by this run.

## Rechecking the December 23 results

The [receipt extract](issue1032-video-receipts.json) separates the CPU
postprocessing run above from four earlier H3 sessions with external scoring.
It retains revisions, protocol or plan digests, request IDs and media hashes.
The logs, local paths, prompts, video files and audio tracks are not included.
Hashes let reviewers match files they already have. Independent decoding,
listening and rescoring require the original media.

**CPU scores.** In `built_in_cpu.video_results`, match each request ID to
`media_by_request`. Average each column of scores within a dimension, treating
false motion detections as zero. Divide imaging quality by 100. For each
dimension use `(value - min) / (max - min)` with the limits in `scoring`.
Compute the weighted mean within each group, then combine quality and
semantic means with weights 4 and 1. The relative loss is
`100 × (1 - candidate / baseline)`, or 0.032500% rounded.

**H3 session timing.** For each entry in `h3_sessions.sessions`, subtract
`start_unix_s` from `end_unix_s`. These were single runs with seed 1231.
The timing includes waiting and excludes subsequent diagnostic scoring.
L3 denotes pixel acceptance and L4 denotes scoring the selected target.

| Session | Search | Final | Elapsed (s) |
|---|---|---|---:|
| Main, full scoring | L4 | L4 | 1,032.29 |
| Explicit final scoring | L3 | L4 | 960.80 |
| Earlier screen on the same scheduler | L3 | L3 | 741.77 |
| Historical default | L3 | L3 | 687.24 |

The first two sessions differed by 71.49 seconds (6.93%). The last two
used pixel acceptance at final, so they do not measure the new default.
All 12 baseline, search and final score records shared the same five media
hashes and the same aggregate (0.7943814020). The timing comparison gives
no estimate of model inference speedup or false acceptance on different
outputs. Audio quality and pre-encoding tensors were not assessed in these
sessions. Formal H3 acceptance remains `INCONCLUSIVE`.

## Recomputing H3 scores for seed 1104

Company policy prevents us from sharing the videos. The
[anonymized CPU VBench scores](issue1032-h3-seed1104.json) let reviewers
recompute the aggregates in the [50-request experiment](https://github.com/InferMatrixLab/InferRSI/pull/1501#issuecomment-7799130422).
They cannot verify the source media, frame checks or scorer outputs
independently. H3 acceptance remains **INCONCLUSIVE**.

This run compared a 10-step baseline with a 4-step candidate. L2 rejected
the first request. Both sides were still scored offline on the entire
custom target to check the decision. Request numbers 1–50 denote paired
positions in this run only. The December 23 sessions used seed 1231 and
different inputs. Only the normalization parameters and weights in the
[scoring table](issue1032-video-receipts.json) are reused below.

| First requests | Baseline | Candidate | Relative loss | Within 1% on aggregate alone |
|---:|---:|---:|---:|:---|
| 5 | 0.7772179420 | 0.8288715312 | −6.645959% | Yes |
| 12 | 0.7730945118 | 0.7879618533 | −1.923095% | Yes |
| 22 | 0.7697442177 | 0.7712889810 | −0.200685% | Yes |
| 50 | 0.8079961521 | 0.7883911074 | +2.426378% | No |

Each row of the JSON contains the request number and two raw scores.
There are 110 pairs across eight dimensions. Average only the requests
rated for each dimension. An absent rating contributes no observation,
whereas a false motion detection counts as zero. Imaging quality uses
a 0–100 scale. Run this Python snippet from the repository root.

```python
import json
from pathlib import Path
from statistics import fmean

root = Path("docs/reviews")
scores = json.loads((root / "issue1032-h3-seed1104.json").read_text(encoding="utf-8"))
rules = json.loads((root / "issue1032-video-receipts.json").read_text(encoding="utf-8"))["scoring"]


def aggregate(n, column):
    groups = {name: [] for name in rules["group_weights"]}
    for name, (group, low, high, weight, divisor) in rules["dimensions"].items():
        rows = scores["video_results"][name]
        value = fmean(row[column] for row in rows if row[0] <= n) / divisor
        groups[group].append((weight, (value - low) / (high - low)))
    total = 0
    for group, weight in rules["group_weights"].items():
        values = groups[group]
        total += weight * sum(w * x for w, x in values) / sum(w for w, x in values)
    return total / sum(rules["group_weights"].values())


for n in (5, 12, 22, 50):
    baseline, candidate = aggregate(n, 1), aggregate(n, 2)
    loss = 100 * (1 - candidate / baseline)
    print(f"{n:2d} {baseline:.10f} {candidate:.10f} {loss:+.6f}%")
```

Only four of the first 22 requests contributed to dynamic degree.
Request 3 added a motion detection on the candidate side. Request 33
offset it with a baseline-only detection. The prefixes overlap and
illustrate order sensitivity for one candidate. They cannot estimate
how often a screen would accept a bad candidate.
