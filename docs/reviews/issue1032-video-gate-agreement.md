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
