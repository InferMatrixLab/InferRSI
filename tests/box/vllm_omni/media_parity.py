"""Decoded video-frame, audio-PCM, and duration comparison helpers for Omni Box parity checks.

The decoder uses PyAV (``av``) or ``ffprobe``/``ffmpeg`` when available; tests also
exercise the pure-array parity and cold-spread threshold derivation helpers directly
without requiring native video codecs.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DecodedMedia:
    """Decoded video + audio payload extracted from an MP4 artifact."""

    video_frames: tuple[bytes, ...]
    width: int
    height: int
    video_timestamps_s: tuple[float, ...]
    video_duration_s: float
    audio_samples: tuple[float, ...]
    audio_sample_rate: int | None
    audio_channels: int
    audio_duration_s: float | None

    def summary(self) -> dict[str, Any]:
        frame_digests = [hashlib.sha256(frame).hexdigest() for frame in self.video_frames]
        audio_bytes = (
            struct.pack(f"<{len(self.audio_samples)}f", *self.audio_samples)
            if self.audio_samples
            else b""
        )
        return {
            "num_frames": len(self.video_frames),
            "width": self.width,
            "height": self.height,
            "video_duration_s": self.video_duration_s,
            "video_timestamps_s": list(self.video_timestamps_s),
            "video_frames_sha256": hashlib.sha256(b"".join(self.video_frames)).hexdigest(),
            "first_frame_sha256": frame_digests[0] if frame_digests else None,
            "last_frame_sha256": frame_digests[-1] if frame_digests else None,
            "audio_sample_count": len(self.audio_samples),
            "audio_sample_rate": self.audio_sample_rate,
            "audio_channels": self.audio_channels,
            "audio_duration_s": self.audio_duration_s,
            "audio_pcm_sha256": hashlib.sha256(audio_bytes).hexdigest(),
        }


@dataclass(frozen=True)
class ParityMetrics:
    """Measured decoded-media differences between two MP4 artifacts."""

    same_shape: bool
    frame_count_delta: int
    video_max_abs_diff: int
    video_mean_abs_diff: float
    video_bit_exact: bool
    video_duration_abs_diff_s: float
    video_timestamp_max_abs_diff_s: float
    audio_sample_count_delta: int
    audio_sample_rate_match: bool
    audio_channels_match: bool
    audio_max_abs_diff: float
    audio_mean_abs_diff: float
    audio_bit_exact: bool
    audio_duration_abs_diff_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParityRule:
    """Frozen parity rule derived from >= 2 independent cold-baseline runs."""

    mode: str
    video_max_abs_diff: int
    video_mean_abs_diff: float
    video_duration_abs_diff_s: float
    video_timestamp_max_abs_diff_s: float
    audio_max_abs_diff: float
    audio_mean_abs_diff: float
    audio_duration_abs_diff_s: float
    cold_pair_count: int
    observed_cold_spread: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_decoded_media(reference: DecodedMedia, candidate: DecodedMedia) -> ParityMetrics:
    """Compare decoded RGB24 video frames, float32 audio samples, and timestamps/durations."""
    frame_count_delta = abs(len(reference.video_frames) - len(candidate.video_frames))
    same_video_shape = (
        frame_count_delta == 0
        and reference.width == candidate.width
        and reference.height == candidate.height
        and all(
            len(a) == len(b)
            for a, b in zip(reference.video_frames, candidate.video_frames, strict=True)
        )
    )
    if same_video_shape and reference.video_frames:
        max_px = 0
        total_px_diff = 0
        total_bytes = 0
        for ref_frame, cand_frame in zip(
            reference.video_frames, candidate.video_frames, strict=True
        ):
            total_bytes += len(ref_frame)
            if ref_frame == cand_frame:
                continue
            for a, b in zip(ref_frame, cand_frame, strict=True):
                diff = abs(a - b)
                if diff > max_px:
                    max_px = diff
                total_px_diff += diff
        mean_px = total_px_diff / total_bytes if total_bytes else 0.0
        video_bit_exact = max_px == 0
    elif same_video_shape:
        max_px, mean_px, video_bit_exact = 0, 0.0, True
    else:
        max_px, mean_px, video_bit_exact = 255, 255.0, False

    ts_match = len(reference.video_timestamps_s) == len(candidate.video_timestamps_s)
    ts_diff = (
        max(
            (
                abs(a - b)
                for a, b in zip(
                    reference.video_timestamps_s, candidate.video_timestamps_s, strict=True
                )
            ),
            default=0.0,
        )
        if ts_match
        else math.inf
    )
    video_dur_diff = abs(reference.video_duration_s - candidate.video_duration_s)

    audio_count_delta = abs(len(reference.audio_samples) - len(candidate.audio_samples))
    sr_match = reference.audio_sample_rate == candidate.audio_sample_rate
    ch_match = reference.audio_channels == candidate.audio_channels
    same_audio_shape = audio_count_delta == 0 and sr_match and ch_match
    if same_audio_shape and reference.audio_samples:
        max_a = 0.0
        sum_a = 0.0
        for a, b in zip(reference.audio_samples, candidate.audio_samples, strict=True):
            diff = abs(a - b)
            if diff > max_a:
                max_a = diff
            sum_a += diff
        mean_a = sum_a / len(reference.audio_samples)
        audio_bit_exact = max_a == 0.0
    elif same_audio_shape:
        max_a, mean_a, audio_bit_exact = 0.0, 0.0, True
    else:
        max_a, mean_a, audio_bit_exact = math.inf, math.inf, False

    if reference.audio_duration_s is None and candidate.audio_duration_s is None:
        audio_dur_diff = 0.0
    elif reference.audio_duration_s is not None and candidate.audio_duration_s is not None:
        audio_dur_diff = abs(reference.audio_duration_s - candidate.audio_duration_s)
    else:
        audio_dur_diff = math.inf

    return ParityMetrics(
        same_shape=same_video_shape and same_audio_shape and ts_match,
        frame_count_delta=frame_count_delta,
        video_max_abs_diff=max_px,
        video_mean_abs_diff=mean_px,
        video_bit_exact=video_bit_exact,
        video_duration_abs_diff_s=video_dur_diff,
        video_timestamp_max_abs_diff_s=ts_diff,
        audio_sample_count_delta=audio_count_delta,
        audio_sample_rate_match=sr_match,
        audio_channels_match=ch_match,
        audio_max_abs_diff=max_a,
        audio_mean_abs_diff=mean_a,
        audio_bit_exact=audio_bit_exact,
        audio_duration_abs_diff_s=audio_dur_diff,
    )


def derive_parity_rule(
    cold_runs: list[DecodedMedia] | tuple[DecodedMedia, ...],
    *,
    margin_factor: float = 1.5,
) -> ParityRule:
    """Derive a frozen parity rule from >= 2 independent cold-baseline runs.

    If all pairwise cold-to-cold comparisons are bit-exact on decoded video
    frames, decoded audio samples, and timestamps/durations, the derived rule is
    strict ``"exact"``. Otherwise, tolerances are derived directly from the
    observed cold-to-cold spread scaled by ``margin_factor``.
    """
    if len(cold_runs) < 2:
        raise ValueError("deriving a parity rule requires at least two independent cold runs")
    if not math.isfinite(margin_factor) or margin_factor < 1.0:
        raise ValueError("margin_factor must be finite and >= 1.0")

    pairs: list[ParityMetrics] = []
    for idx in range(len(cold_runs)):
        for other in range(idx + 1, len(cold_runs)):
            metrics = compare_decoded_media(cold_runs[idx], cold_runs[other])
            if not metrics.same_shape:
                raise ValueError("independent cold baselines disagree on video/audio shape")
            pairs.append(metrics)

    max_v = max(p.video_max_abs_diff for p in pairs)
    mean_v = max(p.video_mean_abs_diff for p in pairs)
    dur_v = max(p.video_duration_abs_diff_s for p in pairs)
    ts_v = max(p.video_timestamp_max_abs_diff_s for p in pairs)
    max_a = max(p.audio_max_abs_diff for p in pairs)
    mean_a = max(p.audio_mean_abs_diff for p in pairs)
    dur_a = max(p.audio_duration_abs_diff_s for p in pairs)

    observed = {
        "video_max_abs_diff": max_v,
        "video_mean_abs_diff": mean_v,
        "video_duration_abs_diff_s": dur_v,
        "video_timestamp_max_abs_diff_s": ts_v,
        "audio_max_abs_diff": max_a,
        "audio_mean_abs_diff": mean_a,
        "audio_duration_abs_diff_s": dur_a,
    }
    exact = all(
        p.video_bit_exact
        and p.audio_bit_exact
        and p.video_duration_abs_diff_s == 0.0
        and p.video_timestamp_max_abs_diff_s == 0.0
        and p.audio_duration_abs_diff_s == 0.0
        for p in pairs
    )
    if exact:
        return ParityRule(
            mode="exact",
            video_max_abs_diff=0,
            video_mean_abs_diff=0.0,
            video_duration_abs_diff_s=0.0,
            video_timestamp_max_abs_diff_s=0.0,
            audio_max_abs_diff=0.0,
            audio_mean_abs_diff=0.0,
            audio_duration_abs_diff_s=0.0,
            cold_pair_count=len(pairs),
            observed_cold_spread=observed,
        )
    return ParityRule(
        mode="tolerance",
        video_max_abs_diff=int(math.ceil(max_v * margin_factor)),
        video_mean_abs_diff=mean_v * margin_factor,
        video_duration_abs_diff_s=dur_v * margin_factor,
        video_timestamp_max_abs_diff_s=ts_v * margin_factor,
        audio_max_abs_diff=max_a * margin_factor,
        audio_mean_abs_diff=mean_a * margin_factor,
        audio_duration_abs_diff_s=dur_a * margin_factor,
        cold_pair_count=len(pairs),
        observed_cold_spread=observed,
    )


def evaluate_parity(metrics: ParityMetrics, rule: ParityRule) -> tuple[bool, list[str]]:
    """Evaluate measured decoded-media metrics against a frozen ``ParityRule``."""
    reasons: list[str] = []
    if not metrics.same_shape:
        reasons.append("decoded video/audio shape or timestamp count mismatch")
    if metrics.video_max_abs_diff > rule.video_max_abs_diff:
        reasons.append(
            f"video_max_abs_diff {metrics.video_max_abs_diff} > {rule.video_max_abs_diff}"
        )
    if metrics.video_mean_abs_diff > rule.video_mean_abs_diff:
        reasons.append(
            f"video_mean_abs_diff {metrics.video_mean_abs_diff:.6g} > "
            f"{rule.video_mean_abs_diff:.6g}"
        )
    if metrics.video_duration_abs_diff_s > rule.video_duration_abs_diff_s:
        reasons.append(
            f"video_duration_abs_diff_s {metrics.video_duration_abs_diff_s:.6g} > "
            f"{rule.video_duration_abs_diff_s:.6g}"
        )
    if metrics.video_timestamp_max_abs_diff_s > rule.video_timestamp_max_abs_diff_s:
        reasons.append(
            f"video_timestamp_max_abs_diff_s {metrics.video_timestamp_max_abs_diff_s:.6g} > "
            f"{rule.video_timestamp_max_abs_diff_s:.6g}"
        )
    if metrics.audio_max_abs_diff > rule.audio_max_abs_diff:
        reasons.append(
            f"audio_max_abs_diff {metrics.audio_max_abs_diff:.6g} > {rule.audio_max_abs_diff:.6g}"
        )
    if metrics.audio_mean_abs_diff > rule.audio_mean_abs_diff:
        reasons.append(
            f"audio_mean_abs_diff {metrics.audio_mean_abs_diff:.6g} > "
            f"{rule.audio_mean_abs_diff:.6g}"
        )
    if metrics.audio_duration_abs_diff_s > rule.audio_duration_abs_diff_s:
        reasons.append(
            f"audio_duration_abs_diff_s {metrics.audio_duration_abs_diff_s:.6g} > "
            f"{rule.audio_duration_abs_diff_s:.6g}"
        )
    return len(reasons) == 0, reasons


def decode_mp4_with_pyav(path: str | Path) -> DecodedMedia:
    """Decode an MP4 file into RGB24 frames, float32 audio samples, and timestamps via PyAV."""
    import av

    video_frames: list[bytes] = []
    video_timestamps: list[float] = []
    width = height = 0
    video_duration_s = 0.0
    audio_samples: list[float] = []
    audio_sample_rate: int | None = None
    audio_channels = 0
    audio_duration_s: float | None = None

    with av.open(str(path)) as container:
        if container.streams.video:
            vstream = container.streams.video[0]
            if vstream.duration is not None and vstream.time_base is not None:
                video_duration_s = float(vstream.duration * vstream.time_base)
            elif container.duration is not None:
                video_duration_s = float(container.duration) / float(av.time_base)
            for frame in container.decode(video=0):
                rgb = frame.to_ndarray(format="rgb24")
                height, width = int(rgb.shape[0]), int(rgb.shape[1])
                video_frames.append(rgb.tobytes())
                if frame.pts is not None and vstream.time_base is not None:
                    video_timestamps.append(float(frame.pts * vstream.time_base))
                else:
                    video_timestamps.append(float(len(video_frames) - 1))

    with av.open(str(path)) as container:
        if container.streams.audio:
            astream = container.streams.audio[0]
            audio_sample_rate = int(astream.rate) if astream.rate else None
            audio_channels = int(astream.channels) if astream.channels else 0
            if astream.duration is not None and astream.time_base is not None:
                audio_duration_s = float(astream.duration * astream.time_base)
            for frame in container.decode(audio=0):
                arr = frame.to_ndarray()
                flat = arr.astype("float32").ravel().tolist()
                audio_samples.extend(float(x) for x in flat)
            if audio_duration_s is None and audio_sample_rate and audio_channels:
                audio_duration_s = len(audio_samples) / float(audio_sample_rate * audio_channels)

    return DecodedMedia(
        video_frames=tuple(video_frames),
        width=width,
        height=height,
        video_timestamps_s=tuple(video_timestamps),
        video_duration_s=video_duration_s,
        audio_samples=tuple(audio_samples),
        audio_sample_rate=audio_sample_rate,
        audio_channels=audio_channels,
        audio_duration_s=audio_duration_s,
    )
