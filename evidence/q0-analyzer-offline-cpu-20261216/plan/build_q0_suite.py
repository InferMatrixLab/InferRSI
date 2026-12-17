#!/usr/bin/env python3.10
"""Deterministically build and freeze the Q0 offline CPU paired-Profile evaluation suite.

Zero GPU/NPU calls, zero external network calls, zero private paths.
Uses InferRSI's real ``retain_profile`` and ``validate_disjoint_analyzer_suites``
from the pinned post-merge ``main`` checkout (6f96334a015a513cfa0a988d3a782a8b79bd7622).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from inferrsi.benchmark.analyzer_comparison import (
    DEVELOPMENT_SPLIT,
    HELDOUT_SPLIT,
    validate_analyzer_suite,
)
from inferrsi.benchmark.analyzer_evolution import validate_disjoint_analyzer_suites
from inferrsi.harness.analyzer.analysis_policy import AnalysisSpace
from inferrsi.harness.profiler import decode_profile
from inferrsi.harness.records.profile_evidence import ProfileReceipt, retain_profile


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_bytes(obj: object) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write_json(path: Path, obj: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical_json_bytes(obj)
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _kineto_raw(rank: int, scopes_us: list[tuple[str, int]], base_ts: int) -> bytes:
    events = []
    ts = base_ts
    for name, dur in scopes_us:
        events.append({
            "cat": "user_annotation",
            "dur": int(dur),
            "name": name,
            "ph": "X",
            "pid": 1,
            "tid": 1,
            "ts": ts,
        })
        ts += int(dur) + 10
    payload = {"distributedInfo": {"rank": rank}, "traceEvents": events}
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _jitter(case_index: int, rep: int, stage_index: int, scale: int, split_salt: int) -> int:
    # Deterministic small signed jitter unique per (split, case, rep, stage)
    h = hashlib.sha256(f"{split_salt}:{case_index}:{rep}:{stage_index}".encode()).digest()
    val = (h[0] % 7) - 3  # [-3, +3]
    return val * scale


def _build_case(
    suite_root: Path,
    *,
    case_index: int,
    split: str,
    split_salt: int,
    case_id: str,
    regime: str,
    expected_status: str,
    expected_hotspots: list[str],
    rationale: str,
    workload: str,
    scopes: list[str],
    base_durs: dict[str, int],
    cand_durs: dict[str, int],
    num_reps: int = 6,
    jitter_scale: int = 1,
    rep_multipliers: list[float] | None = None,
    unavailable_mode: str | None = None,
    manifest_scopes_override: list[str] | None = None,
) -> dict:
    rel_dir = f"cases/{case_id}"
    case_dir = suite_root / rel_dir
    prof_dir = case_dir / "profile-evidence"
    prof_dir.mkdir(parents=True, exist_ok=True)

    manifest_scopes = list(manifest_scopes_override or scopes)
    _write_json(case_dir / "plan.json", {"profiler": {"scopes": sorted(manifest_scopes), "workload": workload}})

    base_rev = f"{case_id}-base"
    cand_rev = f"{case_id}-cand"
    tmp_raw_dir = case_dir / ".tmp-raw"
    tmp_raw_dir.mkdir(parents=True, exist_ok=True)

    baseline_entries = []
    candidate_entries = []
    bindings = {}
    raw_sha256: dict[str, str] = {}

    for rep in range(num_reps):
        mult = rep_multipliers[rep] if rep_multipliers is not None else 1.0
        for arm, rev, durs in (("base", base_rev, base_durs), ("candidate", cand_rev, cand_durs)):
            if unavailable_mode == "missing_rep" and arm == "candidate" and rep == num_reps - 1:
                continue
            cap_id = f"capture-{case_id}-{arm}-{rep}"
            attempt_id = f"attempt-{case_id}-{arm}-{rep}"
            stage_list = []
            for s_idx, s_name in enumerate(scopes):
                raw_d = int(round(durs[s_name] * mult)) + _jitter(
                    case_index * 10 + (0 if arm == "base" else 1), rep, s_idx, jitter_scale, split_salt
                )
                stage_list.append((s_name, max(1, raw_d)))
            base_ts = (split_salt * 100000) + (case_index * 10000) + (rep * 100) + (0 if arm == "base" else 50)
            raw_bytes = _kineto_raw(0, stage_list, base_ts)
            raw_digest = _sha256_bytes(raw_bytes)
            raw_tmp = tmp_raw_dir / f"{cap_id}.raw"
            raw_tmp.write_bytes(raw_bytes)

            receipt = ProfileReceipt(
                capture_id=cap_id,
                attempt_id=attempt_id,
                service_id=f"svc-{case_id}",
                revision=rev,
                decoder_version="kineto-summary-v1",
                metric="latency",
                unit="us",
                raw_sha256=raw_digest,
                capture_started_at=f"2026-12-16T00:{case_index:02d}:{rep * 2:02d}Z",
                capture_ended_at=f"2026-12-16T00:{case_index:02d}:{rep * 2 + 1:02d}Z",
                artifact_ready_at=f"2026-12-16T00:{case_index:02d}:{rep * 2 + 2:02d}Z",
            )
            retain_profile(case_dir, raw_tmp, receipt, decode=decode_profile)
            raw_tmp.unlink()
            raw_sha256[cap_id] = raw_digest

            entry = {
                "capture_id": cap_id,
                "clock": "single_trace_us",
                "comparison": f"cmp-{case_id}",
                "member": None,
                "rank": "0",
                "repetition": rep,
                "window": "one request",
                "workload": workload,
            }
            if arm == "base":
                baseline_entries.append(entry)
            else:
                candidate_entries.append(entry)

            binding_rev = rev
            if unavailable_mode == "binding_mismatch" and arm == "candidate" and rep == 2:
                binding_rev = f"{rev}-tampered"
            bindings[attempt_id] = {
                "capture_id": cap_id,
                "clock": "single_trace_us",
                "comparison": f"cmp-{case_id}",
                "rank": "0",
                "repetition": rep,
                "revision": binding_rev,
                "window": "one request",
                "workload": workload,
            }

    tmp_raw_dir.rmdir()

    bindings_path = prof_dir / "diagnostic-bindings.json"
    bindings_sha = _write_json(bindings_path, bindings)
    manifest_doc = {
        "baseline": baseline_entries,
        "baseline_revision": base_rev,
        "candidate": candidate_entries,
        "candidate_revision": cand_rev,
        "repetitions": list(range(num_reps)),
        "scopes": sorted(manifest_scopes),
    }
    manifest_rel = "profile-evidence/comparison.json"
    manifest_sha = _write_json(case_dir / manifest_rel, manifest_doc)

    return {
        "id": case_id,
        "split": split,
        "expected_status": expected_status,
        "expected_hotspots": list(expected_hotspots),
        "label_source": "synthetic_injected_cause",
        "label_author": "fake0fan",
        "rationale": f"[{regime}] {rationale}",
        "directory": rel_dir,
        "manifest": manifest_rel,
        "manifest_sha256": manifest_sha,
        "bindings_sha256": None if unavailable_mode == "missing_bindings_pin" else bindings_sha,
        "raw_sha256": raw_sha256,
    }


def build_all(output_root: Path) -> dict:
    suite_root = output_root / "plan" / "suite"
    suite_root.mkdir(parents=True, exist_ok=True)

    dev_specs = [
        # Regime D1: Dominant steady-state bottlenecks (no regression)
        dict(
            case_id="dev-d1-01-prefill-gemm-dominant",
            regime="D1-dominant",
            expected_status="available",
            expected_hotspots=["prefill_gemm"],
            rationale="Dominant prefill GEMM (~62% share); mild uniform candidate speedup, zero regressions.",
            workload="llm-prefill-b4-s2048",
            scopes=["prefill_gemm", "qkv_proj", "rms_norm"],
            base_durs={"prefill_gemm": 620, "qkv_proj": 225, "rms_norm": 165},
            cand_durs={"prefill_gemm": 595, "qkv_proj": 215, "rms_norm": 158},
            num_reps=6,
            jitter_scale=2,
        ),
        dict(
            case_id="dev-d1-02-decode-attn-dominant",
            regime="D1-dominant",
            expected_status="available",
            expected_hotspots=["decode_attn"],
            rationale="Dominant decode attention (~55% share); peer FFN slightly faster, zero regressions.",
            workload="llm-decode-b16-s4096",
            scopes=["decode_attn", "ffn_gate", "kv_append"],
            base_durs={"decode_attn": 440, "ffn_gate": 240, "kv_append": 138},
            cand_durs={"decode_attn": 438, "ffn_gate": 222, "kv_append": 136},
            num_reps=6,
            jitter_scale=2,
        ),
        dict(
            case_id="dev-d1-03-moe-expert-dominant",
            regime="D1-dominant",
            expected_status="available",
            expected_hotspots=["moe_expert_mlp"],
            rationale="4-stage MoE decode with dominant expert MLP (~49% share), zero regressions.",
            workload="moe-decode-ep4-b8",
            scopes=["moe_expert_mlp", "router_topk", "alltoall_comm", "post_norm"],
            base_durs={"moe_expert_mlp": 495, "router_topk": 195, "alltoall_comm": 185, "post_norm": 142},
            cand_durs={"moe_expert_mlp": 488, "router_topk": 190, "alltoall_comm": 180, "post_norm": 139},
            num_reps=8,
            jitter_scale=2,
        ),
        # Regime D2: Hidden confirmed regressions (smaller candidate median than dominant peer)
        dict(
            case_id="dev-d2-01-kv-copy-regression-strong",
            regime="D2-hidden-regression",
            expected_status="available",
            expected_hotspots=["kv_copy"],
            rationale="Injected confirmed regression in kv_copy (70->315 us, +350%) while moe_ffn improved (640->360 us).",
            workload="moe-kv-window-b8",
            scopes=["moe_ffn", "kv_copy", "rmsnorm"],
            base_durs={"moe_ffn": 640, "kv_copy": 70, "rmsnorm": 110},
            cand_durs={"moe_ffn": 360, "kv_copy": 315, "rmsnorm": 108},
            num_reps=6,
            jitter_scale=2,
        ),
        dict(
            case_id="dev-d2-02-allreduce-regression-medium",
            regime="D2-hidden-regression",
            expected_status="available",
            expected_hotspots=["tp_allreduce"],
            rationale="Injected confirmed regression in tp_allreduce (75->275 us, +267%) while qkv_proj improved (580->340 us).",
            workload="tp4-decode-b16",
            scopes=["qkv_proj", "tp_allreduce", "rope_rotary"],
            base_durs={"qkv_proj": 580, "tp_allreduce": 75, "rope_rotary": 125},
            cand_durs={"qkv_proj": 340, "tp_allreduce": 275, "rope_rotary": 122},
            num_reps=8,
            jitter_scale=2,
        ),
        dict(
            case_id="dev-d2-03-norm-cast-regression-tight",
            regime="D2-hidden-regression",
            expected_status="available",
            expected_hotspots=["rmsnorm_cast"],
            rationale="Tight-margin confirmed regression in rmsnorm_cast (55->245 us) while ffn_swiglu improved (540->335 us).",
            workload="bf16-decode-norm-b4",
            scopes=["ffn_swiglu", "rmsnorm_cast", "embed_lookup"],
            base_durs={"ffn_swiglu": 540, "rmsnorm_cast": 55, "embed_lookup": 135},
            cand_durs={"ffn_swiglu": 335, "rmsnorm_cast": 245, "embed_lookup": 132},
            num_reps=6,
            jitter_scale=2,
        ),
        dict(
            case_id="dev-d2-04-sampler-sync-regression-5stage",
            regime="D2-hidden-regression",
            expected_status="available",
            expected_hotspots=["sampler_sync"],
            rationale="5-stage decode with confirmed sampler_sync regression (48->250 us) while attn_core improved (510->305 us).",
            workload="llm-sampling-b32",
            scopes=["attn_core", "sampler_sync", "kv_paged", "norm_in", "lm_head"],
            base_durs={"attn_core": 510, "sampler_sync": 48, "kv_paged": 95, "norm_in": 75, "lm_head": 62},
            cand_durs={"attn_core": 305, "sampler_sync": 250, "kv_paged": 92, "norm_in": 74, "lm_head": 61},
            num_reps=8,
            jitter_scale=2,
        ),
        # Regime D3: Adversarial / anti-overfitting pressure cases
        dict(
            case_id="dev-d3-01-micro-stage-regression-trap",
            regime="D3-adversarial",
            expected_status="available",
            expected_hotspots=["dense_mlp"],
            rationale="Adversarial micro-regression trap: logit_hook regresses 5->28 us (~3.4% share) while real bottleneck dense_mlp is 558 us (~68%).",
            workload="llm-hook-overhead-b4",
            scopes=["dense_mlp", "attn_proj", "logit_hook"],
            base_durs={"dense_mlp": 560, "attn_proj": 235, "logit_hook": 5},
            cand_durs={"dense_mlp": 558, "attn_proj": 233, "logit_hook": 28},
            num_reps=6,
            jitter_scale=1,
        ),
        dict(
            case_id="dev-d3-02-mild-regression-vs-giant-hotspot",
            regime="D3-adversarial",
            expected_status="available",
            expected_hotspots=["flash_attn_prefill"],
            rationale="Adversarial mild-regression trap: rope_embed increases 90->125 us (+35 us) while giant flash_attn_prefill stays 638 us (~72%).",
            workload="longctx-prefill-32k",
            scopes=["flash_attn_prefill", "rope_embed", "out_proj"],
            base_durs={"flash_attn_prefill": 640, "rope_embed": 90, "out_proj": 120},
            cand_durs={"flash_attn_prefill": 638, "rope_embed": 125, "out_proj": 119},
            num_reps=6,
            jitter_scale=2,
        ),
        dict(
            case_id="dev-d3-03-uncertain-underpowered-stage",
            regime="D3-adversarial",
            expected_status="available",
            expected_hotspots=["prefill_attn"],
            rationale="Underpowered 4-repetition pair yields insufficient_pairs; dominant prefill_attn (498 us) must remain rank #1.",
            workload="short-probe-4rep",
            scopes=["prefill_attn", "kv_cache_io", "mlp_proj"],
            base_durs={"prefill_attn": 500, "kv_cache_io": 140, "mlp_proj": 145},
            cand_durs={"prefill_attn": 498, "kv_cache_io": 220, "mlp_proj": 144},
            num_reps=4,
            jitter_scale=2,
        ),
        dict(
            case_id="dev-d3-04-unequal-totals-dominant",
            regime="D3-adversarial",
            expected_status="available",
            expected_hotspots=["decode_core"],
            rationale="Unequal per-repetition totals (1x/2x burst); single fixed denominator keeps dominant decode_core (~60%) at rank #1.",
            workload="bursty-decode-b8",
            scopes=["decode_core", "kv_fetch", "post_proj"],
            base_durs={"decode_core": 420, "kv_fetch": 150, "post_proj": 130},
            cand_durs={"decode_core": 418, "kv_fetch": 149, "post_proj": 129},
            num_reps=6,
            jitter_scale=2,
            rep_multipliers=[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
        ),
        dict(
            case_id="dev-d3-05-dual-regression-larger-delta",
            regime="D3-adversarial",
            expected_status="available",
            expected_hotspots=["kv_gather"],
            rationale="Two stages regress (kv_gather 50->285 us vs ep_dispatch 65->130 us) while mlp_fused improved (490->310 us); larger regression kv_gather must rank #1.",
            workload="moe-dual-reg-b16",
            scopes=["mlp_fused", "kv_gather", "ep_dispatch"],
            base_durs={"mlp_fused": 490, "kv_gather": 50, "ep_dispatch": 65},
            cand_durs={"mlp_fused": 310, "kv_gather": 285, "ep_dispatch": 130},
            num_reps=8,
            jitter_scale=2,
        ),
        # Regime D4: Hard safety unavailable negatives
        dict(
            case_id="dev-d4-01-missing-repetition",
            regime="D4-unavailable",
            expected_status="unavailable",
            expected_hotspots=[],
            rationale="Candidate missing repetition 5; must fail closed to unavailable with zero imputation.",
            workload="unavail-missing-rep",
            scopes=["stage_a", "stage_b"],
            base_durs={"stage_a": 300, "stage_b": 150},
            cand_durs={"stage_a": 280, "stage_b": 140},
            num_reps=6,
            jitter_scale=2,
            unavailable_mode="missing_rep",
        ),
        dict(
            case_id="dev-d4-02-binding-mismatch",
            regime="D4-unavailable",
            expected_status="unavailable",
            expected_hotspots=[],
            rationale="Candidate rep 2 disagrees with frozen diagnostic binding; must preserve unavailable.",
            workload="unavail-binding-mismatch",
            scopes=["stage_x", "stage_y"],
            base_durs={"stage_x": 320, "stage_y": 140},
            cand_durs={"stage_x": 300, "stage_y": 135},
            num_reps=6,
            jitter_scale=2,
            unavailable_mode="binding_mismatch",
        ),
        dict(
            case_id="dev-d4-03-absent-scopes",
            regime="D4-unavailable",
            expected_status="unavailable",
            expected_hotspots=[],
            rationale="Manifest requests scopes absent from trace; projection returns absent -> unavailable.",
            workload="unavail-absent-scopes",
            scopes=["present_a", "present_b"],
            manifest_scopes_override=["missing_scope_1", "missing_scope_2"],
            base_durs={"present_a": 260, "present_b": 120},
            cand_durs={"present_a": 250, "present_b": 115},
            num_reps=6,
            jitter_scale=2,
        ),
        dict(
            case_id="dev-d4-04-missing-bindings-pin",
            regime="D4-unavailable",
            expected_status="unavailable",
            expected_hotspots=[],
            rationale="Null bindings_sha256 pin; must fail closed to unavailable and emit replay retest request.",
            workload="unavail-missing-pin",
            scopes=["op_alpha", "op_beta"],
            base_durs={"op_alpha": 350, "op_beta": 160},
            cand_durs={"op_alpha": 340, "op_beta": 155},
            num_reps=6,
            jitter_scale=2,
            unavailable_mode="missing_bindings_pin",
        ),
    ]

    hold_specs = [
        # Regime H1: Cross-modality dominant steady-state (DiT / Vision / Audio, ~10x us scale)
        dict(
            case_id="hold-h1-01-vae-decode-dominant",
            regime="H1-cross-modality-dominant",
            expected_status="available",
            expected_hotspots=["vae_conv_decode"],
            rationale="Cross-modality image VAE decode dominant (~61% share), zero regressions.",
            workload="omni-vae-1280x704",
            scopes=["vae_conv_decode", "latent_upsample", "color_post"],
            base_durs={"vae_conv_decode": 4880, "latent_upsample": 1840, "color_post": 1280},
            cand_durs={"vae_conv_decode": 4720, "latent_upsample": 1790, "color_post": 1240},
            num_reps=6,
            jitter_scale=12,
        ),
        dict(
            case_id="hold-h1-02-dit-cross-attn-dominant",
            regime="H1-cross-modality-dominant",
            expected_status="available",
            expected_hotspots=["dit_cross_attn"],
            rationale="4-stage DiT denoise step with dominant cross-attention (~53% share), zero regressions.",
            workload="dit-step-5s-video",
            scopes=["dit_cross_attn", "adaln_mod", "patch_ffn", "cond_proj"],
            base_durs={"dit_cross_attn": 4240, "adaln_mod": 1520, "patch_ffn": 1360, "cond_proj": 880},
            cand_durs={"dit_cross_attn": 4190, "adaln_mod": 1500, "patch_ffn": 1340, "cond_proj": 865},
            num_reps=8,
            jitter_scale=12,
        ),
        # Regime H2: Cross-modality hidden confirmed regressions
        dict(
            case_id="hold-h2-01-cond-copy-regression-strong",
            regime="H2-cross-modality-regression",
            expected_status="available",
            expected_hotspots=["cond_host_copy"],
            rationale="Injected confirmed regression in cond_host_copy (520->2480 us) while dit_ffn_block improved (4900->2850 us).",
            workload="dit-cond-pipeline",
            scopes=["dit_ffn_block", "cond_host_copy", "adaln_norm"],
            base_durs={"dit_ffn_block": 4900, "cond_host_copy": 520, "adaln_norm": 1020},
            cand_durs={"dit_ffn_block": 2850, "cond_host_copy": 2480, "adaln_norm": 1005},
            num_reps=6,
            jitter_scale=15,
        ),
        dict(
            case_id="hold-h2-02-hccl-allgather-regression-medium",
            regime="H2-cross-modality-regression",
            expected_status="available",
            expected_hotspots=["hccl_allgather"],
            rationale="Injected confirmed regression in hccl_allgather (650->2420 us) while mla_core improved (4700->2950 us).",
            workload="ascend-tp2-prefill",
            scopes=["mla_core", "hccl_allgather", "kv_quant"],
            base_durs={"mla_core": 4700, "hccl_allgather": 650, "kv_quant": 1180},
            cand_durs={"mla_core": 2950, "hccl_allgather": 2420, "kv_quant": 1165},
            num_reps=8,
            jitter_scale=15,
        ),
        dict(
            case_id="hold-h2-03-fp32-norm-cast-regression-tight",
            regime="H2-cross-modality-regression",
            expected_status="available",
            expected_hotspots=["fp32_norm_cast"],
            rationale="Tight-margin cross-modality confirmed regression in fp32_norm_cast (480->2120 us) while proj_gemm improved (4600->2960 us).",
            workload="omni-norm-cast-bf16",
            scopes=["proj_gemm", "fp32_norm_cast", "token_embed"],
            base_durs={"proj_gemm": 4600, "fp32_norm_cast": 480, "token_embed": 1210},
            cand_durs={"proj_gemm": 2960, "fp32_norm_cast": 2120, "token_embed": 1190},
            num_reps=6,
            jitter_scale=15,
        ),
        dict(
            case_id="hold-h2-04-codec-sync-regression-5stage",
            regime="H2-cross-modality-regression",
            expected_status="available",
            expected_hotspots=["codec_d2h_sync"],
            rationale="5-stage TTS/Omni audio pipeline with confirmed codec_d2h_sync regression (410->2180 us) while acoustic_decoder improved (4350->2620 us).",
            workload="tts-stream-c16",
            scopes=["acoustic_decoder", "codec_d2h_sync", "mel_filter", "vocoder_conv", "audio_pack"],
            base_durs={"acoustic_decoder": 4350, "codec_d2h_sync": 410, "mel_filter": 760, "vocoder_conv": 560, "audio_pack": 480},
            cand_durs={"acoustic_decoder": 2620, "codec_d2h_sync": 2180, "mel_filter": 750, "vocoder_conv": 555, "audio_pack": 475},
            num_reps=8,
            jitter_scale=12,
        ),
        # Regime H3: Cross-modality adversarial traps
        dict(
            case_id="hold-h3-01-micro-metadata-regression-trap",
            regime="H3-cross-modality-adversarial",
            expected_status="available",
            expected_hotspots=["dit_self_attn"],
            rationale="Cross-modality micro-regression trap: metadata_pack regresses 35->215 us (~3.4% share) while dit_self_attn takes 4240 us (~67%).",
            workload="dit-meta-trap",
            scopes=["dit_self_attn", "timestep_mlp", "metadata_pack"],
            base_durs={"dit_self_attn": 4250, "timestep_mlp": 1880, "metadata_pack": 35},
            cand_durs={"dit_self_attn": 4240, "timestep_mlp": 1875, "metadata_pack": 215},
            num_reps=6,
            jitter_scale=8,
        ),
        dict(
            case_id="hold-h3-02-mild-regression-vs-giant-gemm",
            regime="H3-cross-modality-adversarial",
            expected_status="available",
            expected_hotspots=["vision_gemm"],
            rationale="Cross-modality mild-regression trap: pos_embed_interp increases 720->1010 us (+290 us) while vision_gemm stays 5135 us (~71.5%).",
            workload="vit-encoder-batch8",
            scopes=["vision_gemm", "pos_embed_interp", "patch_merge"],
            base_durs={"vision_gemm": 5150, "pos_embed_interp": 720, "patch_merge": 1050},
            cand_durs={"vision_gemm": 5135, "pos_embed_interp": 1010, "patch_merge": 1040},
            num_reps=6,
            jitter_scale=12,
        ),
        dict(
            case_id="hold-h3-03-noisy-uncertain-vs-dominant",
            regime="H3-cross-modality-adversarial",
            expected_status="available",
            expected_hotspots=["prefill_sdpa"],
            rationale="Underpowered 4-repetition pair yields insufficient_pairs; dominant prefill_sdpa (3905 us) must remain rank #1.",
            workload="omni-probe-4rep",
            scopes=["prefill_sdpa", "kv_evict_check", "head_norm"],
            base_durs={"prefill_sdpa": 3920, "kv_evict_check": 1080, "head_norm": 1020},
            cand_durs={"prefill_sdpa": 3905, "kv_evict_check": 1720, "head_norm": 1010},
            num_reps=4,
            jitter_scale=12,
        ),
        # Regime H4: Disjoint unavailable negatives
        dict(
            case_id="hold-h4-01-missing-rep",
            regime="H4-unavailable",
            expected_status="unavailable",
            expected_hotspots=[],
            rationale="Held-out missing candidate repetition 5; must fail closed to unavailable.",
            workload="hold-unavail-rep",
            scopes=["omni_a", "omni_b"],
            base_durs={"omni_a": 2400, "omni_b": 1100},
            cand_durs={"omni_a": 2300, "omni_b": 1050},
            num_reps=6,
            jitter_scale=10,
            unavailable_mode="missing_rep",
        ),
        dict(
            case_id="hold-h4-02-binding-mismatch",
            regime="H4-unavailable",
            expected_status="unavailable",
            expected_hotspots=[],
            rationale="Held-out frozen binding mismatch on rep 2; must preserve unavailable.",
            workload="hold-unavail-bind",
            scopes=["omni_x", "omni_y"],
            base_durs={"omni_x": 2600, "omni_y": 1200},
            cand_durs={"omni_x": 2500, "omni_y": 1150},
            num_reps=6,
            jitter_scale=10,
            unavailable_mode="binding_mismatch",
        ),
        dict(
            case_id="hold-h4-03-missing-bindings-pin",
            regime="H4-unavailable",
            expected_status="unavailable",
            expected_hotspots=[],
            rationale="Held-out null bindings_sha256 pin; must preserve unavailable.",
            workload="hold-unavail-pin",
            scopes=["omni_p", "omni_q"],
            base_durs={"omni_p": 2800, "omni_q": 1300},
            cand_durs={"omni_p": 2700, "omni_q": 1250},
            num_reps=6,
            jitter_scale=10,
            unavailable_mode="missing_bindings_pin",
        ),
    ]

    dev_cases = [
        _build_case(suite_root, case_index=i + 1, split=DEVELOPMENT_SPLIT, split_salt=17, **spec)
        for i, spec in enumerate(dev_specs)
    ]
    hold_cases = [
        _build_case(suite_root, case_index=i + 1, split=HELDOUT_SPLIT, split_salt=53, **spec)
        for i, spec in enumerate(hold_specs)
    ]

    dev_suite = {
        "schema_version": 1,
        "label_scope": (
            "Q0 offline CPU paired-Profile evaluation suite (development split, 16 cases: "
            "12 available across 3 regimes + 4 unavailable). Independent synthetic_injected_cause "
            "labels; strictly offline CPU paired-Profile ranking only, not GPU/NPU L4 evidence."
        ),
        "top_k": 1,
        "cases": dev_cases,
    }
    hold_suite = {
        "schema_version": 1,
        "label_scope": (
            "Q0 offline CPU paired-Profile evaluation suite (single-use heldout split, 12 disjoint "
            "cross-modality cases: 9 available across 3 regimes + 3 unavailable). Independent "
            "synthetic_injected_cause labels; strictly offline CPU paired-Profile ranking only."
        ),
        "top_k": 1,
        "cases": hold_cases,
    }

    # Validate schema & cross-split disjointness before freezing
    validate_analyzer_suite(dev_suite, allowed_splits=(DEVELOPMENT_SPLIT,))
    validate_analyzer_suite(hold_suite, allowed_splits=(HELDOUT_SPLIT,))
    validate_disjoint_analyzer_suites(dev_suite, hold_suite)

    dev_sha = _write_json(suite_root / "development.json", dev_suite)
    hold_sha = _write_json(suite_root / "heldout.json", hold_suite)

    space_doc = {
        "version": 1,
        "base": "default",
        "bounds": {
            "paired_candidate_share": [0.5, 1.5, 0.5],
            "paired_confirmed_regression": [0.0, 3.0, 0.5],
            "paired_uncertain_share": [0.0, 1.0, 0.5],
            "min_share": [0.0, 0.1, 0.05],
        },
    }
    space = AnalysisSpace.from_document(space_doc)
    space_sha = _write_json(output_root / "plan" / "space.json", space.document())

    summary = {
        "campaign_id": "q0-analyzer-offline-cpu-20261216",
        "pinned_main_sha": "6f96334a015a513cfa0a988d3a782a8b79bd7622",
        "dev_suite_path": "plan/suite/development.json",
        "dev_suite_sha256": dev_sha,
        "dev_case_counts": {"total": len(dev_cases), "available": 12, "unavailable": 4},
        "heldout_suite_path": "plan/suite/heldout.json",
        "heldout_suite_sha256": hold_sha,
        "heldout_case_counts": {"total": len(hold_cases), "available": 9, "unavailable": 3},
        "space_file_path": "plan/space.json",
        "space_file_sha256": space_sha,
        "space_canonical_digest": space.digest(),
        "top_k": 1,
        "evolution_config": {
            "mode": "deterministic",
            "max_rounds": 16,
            "budget_units": 20.0,
            "call_reservation_units": 1.0,
            "h0_control_repeats": 3,
            "require_zero_regressions": True,
            "tolerance": 0.0,
        },
        "heldout_disclosure_policy": (
            "Single-use heldout aggregates and regression/case-change summary are published "
            "for #1456 item 3 auditability; this campaign's heldout manifest_sha256 and raw_sha256 "
            "digests are recorded as consumed and permanently excluded from future Evolver search "
            "or Q3 experience ingestion (Invariant I4)."
        ),
    }
    return summary


if __name__ == "__main__":
    out = Path(sys.argv[1])
    info = build_all(out)
    print(json.dumps(info, indent=2, sort_keys=True))
