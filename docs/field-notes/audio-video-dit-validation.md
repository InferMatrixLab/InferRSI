# Checking an audio-video diffusion transformer optimization

This author-reported field note describes a private inference experiment. The
model, weights and build artifacts are unavailable for independent reproduction.

## Which output changed first?

The baseline and candidate started from the same noise and conditioning. A
diagnostic run compared the audio and video latents after each denoising step.
The final comparisons used decoded video pixels and audio waveform samples
before file encoding.

These comparisons answer different questions. A first mismatch in a latent
identifies a denoising step to investigate. If the latent sequences match but
the decoded arrays differ, the decoders are the next comparison point. When
comparing delivered MP4s, record the encoder settings as well. Video encoding
can change pixel values even when its input frames match.

## What did the timer include?

Per-step tensor comparison required synchronization, so the diagnostic run
could not supply the timing result. A separate run warmed both revisions and
timed complete denoising loops on the same accelerator. On a second accelerator
the experiment repeated the baseline and candidate pair. The per-device pairs
preserved the comparison when the devices had different absolute runtimes.

The measured interval covered the diffusion transformer steps. Service
throughput would require a separate request workload. Changes promoted
together had one paired timing result. Attributing a gain to one of those
changes would require a separate ablation.

See the [Omni experiment contract](../../src/inferrsi/knowledge/data/skill_library/workflows/governance/rsi-evidence/references/omni-experiments.md)
for related reference and trial checks.
