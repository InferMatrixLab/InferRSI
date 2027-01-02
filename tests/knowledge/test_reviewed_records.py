"""Scope and provenance checks over the authored Records, without a device or network."""

import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic.decision_view import DecisionReader, RecordPin
from inferrsi.knowledge.atomic.source_catalog import decode_record
from tests.knowledge.record_fixtures import READY, ready_record, ready_record_bytes

RECORDS = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library/records"
CUDA = "vllm_omni.cuda.diffusion.minimax_h3_"
KV = "vllm_omni.ascend.diffusion.minimax_h3_reference_kv_reuse"
SP = "vllm_omni.ascend.diffusion.minimax_h3_sp_head_buckets"
QWEN = "vllm_omni.ascend.diffusion.qwen_image_21_eager_t2i"
METHOD = "vllm_omni.common.diffusion.measurement_and_profiling"


def _read(identity, purpose, *, expect_absent=False, records_root=RECORDS, **target):
    if records_root is None and identity == READY:
        raw = ready_record_bytes()
        doc = decode_record(identity + ".json", raw)
    else:
        path = records_root / (identity + ".json")
        raw = path.read_bytes()
        doc = decode_record(path.name, raw)
    ref = "package:" + identity
    pin = RecordPin.from_reviewed(ref, "candidate", sha256(raw).hexdigest(), doc)
    assert pin.verified and not pin.measured
    last = max(row["review"]["checked_through"] for group in ("claims", "recommendations")
               for row in doc.get(group, []))
    last = max(last, doc.get("scope_review", {}).get("rechecked_at", last))
    now = datetime.fromisoformat(last.replace("Z", "+00:00"))
    source = {("candidate", ref): raw}
    reader = DecisionReader("candidate", (pin,), lambda gen, item: source.get((gen, item.ref)))
    view = reader.read(ref, target=target, purpose=purpose, as_of=now)
    if expect_absent:
        assert view is None
        return
    assert view is not None
    assert view.receipt["sha256"] == sha256(view.body).hexdigest()
    body = json.loads(view.body)
    assert [r["id"] for r in body["items"]] == [r["id"] for r in view.receipt["delivered"]]
    assert all(item["limitations"] for item in body["items"])
    source.clear()
    assert reader.read(ref, target=target, purpose=purpose, as_of=now) is None
    return view.body, {item["id"]: item for item in body["items"]}


@pytest.mark.parametrize(("identity", "model", "amount", "source", "qualifier"), [
    (KV, "MiniMax-H3", b"15.80%", b"85d63868", b"One request"),
    (SP, "MiniMax-H3", b"4.174%", b"c36a9b69", b"hashes differ"),
    (QWEN, "Qwen-Image-2.1-Turbo", b"2459.6", b"399cc01d1", b"726b21a5e"),
    (CUDA + "adaln_schedule_cache", "MiniMax-H3", b"1298497", b"635215a9", b"One steady"),
    (CUDA + "cuda_mxfp8", "MiniMax-H3", b"0.00080053", b"0c248c84", b"One prompt"),
    (CUDA + "fp32_modulation", "MiniMax-H3", b"39.55", b"7d74126f", b"SKU"),
    (CUDA + "qk_norm_rope", "MiniMax-H3", b"3.18%", b"0d0d42fe", b"One warmup"),
    (CUDA + "ref2va_teacache", "MiniMax-H3", b"221240", b"f86bd6ad", b"One illustrated"),
    (CUDA + "vae_stacked_tiling", "MiniMax-H3", b"4387", b"b1888745", b"three decodes"),
])
def test_author_reports_remain_historical(identity, model, amount, source, qualifier):
    target = {"backend": identity.split(".")[1], "model": model, "engine_version": "0.30.0"}
    body, items = _read(identity, "observation", **target)
    assert amount in body and source in body and qualifier in body
    assert all(item["restrictions"] == ["historical_only"] and item["evidence"]
               for item in items.values())
    for purpose in ("effect", "quality"):
        warning, items = _read(identity, purpose, **target)
        assert not items and b"missing_measurement" in warning and amount not in warning
    action, _ = _read(identity, "action", **target)
    assert amount not in action


@pytest.mark.parametrize("version", ["0.28.0", "0.30.0", None])
def test_layout_audit_tracks_the_port_instead_of_the_measured_revision(version):
    target = {"model": "MiniMax-H3", "backend": "ascend"}
    if version:
        target["engine_version"] = version
    body, items = _read(KV, "action", **target)
    assert "check-refresh-accuracy" in items and b"15.80%" not in body
    if version == "0.30.0":
        assert [row["id"] for row in items["audit-shards"]["requires"]] == ["kv-layout"]
    else:
        assert "audit-shards" not in items


def test_qwen_action_cannot_generalize_a_reported_oom_to_another_device():
    target = dict(model="Qwen-Image-2.1-Turbo", backend="ascend", engine_version="0.31.0",
                  dtype="BF16", workload="eager-t2i-1280x704-8")
    for hardware in ("910B1", "910B3"):
        body, items = _read(QWEN, "action", hardware=hardware, **target)
        assert "compare-pairs" in items and b"2425.5" not in body
        assert ("budget-residency" in items) == (hardware == "910B1")
        assert ("qualify-vae" in items) == (hardware == "910B1")


def test_compression_regression_stays_historical_and_separate_from_capacity_checks():
    identity = "lmdeploy.cuda.llm.kv_quantization_capacity_cost"
    body, observed = _read(identity, "observation", backend="cuda")
    assert observed["capacity-counterexample"]["restrictions"] == ["historical_only"]
    assert b"2186.7 to 2027.0" in body and b"5.888 to 6.348" in body
    target = dict(model="Qwen3-30B-A3B-Base", hardware="H200",
                  workload="ShareGPT-c64-n5000", backend="cuda")
    for purpose in ("effect", "quality"):
        warning, items = _read(identity, purpose, **target)
        assert not items and b"missing_measurement" in warning and b"2186.7" not in warning
    body, items = _read(identity, "action", **target)
    assert [row["id"] for row in items["qualify-capacity"]["requires"]] == ["quantizer-modes"]
    assert b"2027.0" not in body


def test_fa3_hardware_gate_does_not_hide_the_dispatch_audit():
    identity = "flashattention.cuda.attention.generation_specific_dispatch"
    for hardware in ("H100", "H800", "B200"):
        target = dict(backend="cuda", hardware=hardware)
        _, claims = _read(identity, "mechanism", **target)
        assert "entry-points" in claims
        assert ("fa3-capability" in claims) == (hardware in {"H100", "H800"})
        _, actions = _read(identity, "action", **target)
        assert "audit-dispatch" in actions


def test_triton_tutorial_restricts_kernel_advice_to_the_reviewed_backends():
    identity = "triton.common.kernel.bandwidth_fusion_resource_limits"
    for backend in ("cuda", "rocm", "ascend"):
        _, actions = _read(identity, "action", backend=backend)
        assert ("test-fusion" in actions) == (backend in {"cuda", "rocm"})


def test_profiling_method_needs_no_claim_of_device_performance():
    _, methods = _read(METHOD, "procedure", backend="rocm")
    assert len(methods) == 4 and all(m["use"] == "procedure" for m in methods.values())
    _, actions = _read(METHOD, "action", backend="rocm")
    assert [r["id"] for r in actions["split-traces"]["requires"]] == [
        "timing-boundaries", "stage-attribution",
    ]
    assert all(row["evidence"] for row in actions["split-traces"]["requires"])


def test_mxfp8_conversion_advice_is_bound_to_the_reviewed_engine():
    target = dict(model="MiniMax-H3", backend="cuda")
    for version in ("0.29.0", "0.30.0"):
        _, actions = _read(CUDA + "cuda_mxfp8", "action", engine_version=version, **target)
        assert "record-device" in actions
        for name in ("verify-conversion", "separate-paths"):
            assert (name in actions) == (version == "0.29.0")


def test_bf16_reference_and_dispatch_are_separate_checks():
    target = dict(model="MiniMax-H3", backend="cuda")
    for dtype in ("BF16", "FP16"):
        _, actions = _read(CUDA + "qk_norm_rope", "action", dtype=dtype, **target)
        assert "verify-dispatch" in actions
        assert ("validate-tolerance" in actions) == (dtype == "BF16")


def test_modulation_guard_keeps_both_review_findings():
    _, actions = _read(CUDA + "fp32_modulation", "action", model="MiniMax-H3", backend="cuda")
    requirements = actions["guard-kernel"]["requires"]
    assert {r["id"] for r in requirements} == {"platform-guard", "column-stride"}
    comments = {e["url"].rsplit("/", 1)[-1] for r in requirements for e in r["evidence"]
                if "/pulls/comments/" in e["url"] and len(e["content_sha256"]) == 64}
    assert comments == {"3809815474", "3809815639"}


@pytest.mark.parametrize(("record", "action", "requirements"), [
    ("codec_constants_and_state", "isolate-codec", {"codebooks", "stream-history"}),
    ("fixed_customvoice_prompt", "check-prompt", {"prefix-key", "request-text"}),
    ("graph_batching_state_ownership", "check-replay", {"slot-ownership", "prefill-padding"}),
])
def test_qwen_tts_visible_only_for_the_reviewed_model_and_backend(record, action, requirements):
    identity = "qwen3_tts_engine.ascend.audio." + record
    model = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    target = dict(model=model, backend="ascend")
    _, actions = _read(identity, "action", **target)
    assert set(actions) == {action}
    assert {row["id"] for row in actions[action]["requires"]} == requirements
    for other in ({"backend": "ascend"}, dict(model=model, backend="cuda")):
        _, actions = _read(identity, "action", **other)
        assert not actions
    for purpose in ("effect", "quality"):
        _read(identity, purpose, expect_absent=True, **target)
    if action == "isolate-codec":
        for dtype in ("BF16", "FP16"):
            _, items = _read(identity, "mechanism", dtype=dtype, **target)
            assert set(items) == requirements | ({"snake-dispatch"} if dtype == "BF16" else set())


@pytest.mark.parametrize(("identity", "action", "basis"), [
    ("sglang.common.llm.parallelism_and_extension", "trace-placement", {"groups", "pd"}),
    ("sglang.common.llm.runtime_radix_hicache", "balance-cache-refs", {"radix", "components"}),
    ("sglang.common.llm.tuning_and_validation", "retain-failures",
     {"warmup", "reporting", "metrics"}),
    ("vllm.common.llm.bounded_serving_measurement", "freeze-config",
     {"parallel-rules", "world-size", "sampling"}),
    ("vllm.common.llm.extension_correctness_gates", "check-boundaries", {"connector", "sampler"}),
    ("vllm.common.llm.runtime_and_kv_ownership", "account-draft-and-kv",
     {"step", "pool", "draft-slots", "delay-release", "send-complete"}),
    ("sglang_omni.common.audio.serving_and_streaming_quality", "investigate-load",
     {"outcomes", "tts-run"}),
    ("sglang_omni.common.omni.extension_lifecycle_validation", "test-late-result",
     {"integration", "lifetime", "races"}),
    ("sglang_omni.common.omni.pipeline_state_and_transport", "check-handoff",
     {"transport", "abort"}),
    ("strata.common.llm.architecture_search_space", "budget-window",
     {"residency", "verification"}),
    ("strata.common.llm.controlled_execution_tuning", "repeat-pairs",
     {"calibration", "bench"}),
    ("strata.common.llm.engine_validation_contract", "freeze-gates",
     {"paired-run", "report"}),
])
def test_engine_guidance_cites_the_action_without_delivering_linked_skills(identity, action, basis):
    body, actions = _read(identity, "action", backend="cuda")
    assert len(actions) == 2
    evidence = actions[action]["evidence"]
    doc = json.loads((RECORDS / (identity + ".json")).read_bytes())
    expected = {item["url"]: item["locator"] for item in doc["sources"] if item["id"] in basis}
    assert len(expected) == len(evidence) == len(basis)
    assert {item["url"]: item["locator"] for item in evidence} == expected
    assert all(item["commit"] in item["url"] and "#L" in item["url"] for item in evidence)
    assert b"skill_documents" not in body and b"data/skill_library" not in body
    for purpose in ("effect", "quality"):
        _read(identity, purpose, expect_absent=True, backend="cuda")


@pytest.mark.parametrize(("slug", "action", "basis"), [
    ("cross_stream_dependency", "trace-streams", {"dependencies", "sync-target"}),
    ("evaluation_completion", "time-completion", {"submission", "completion"}),
    ("post_detachment_buffer_lifetime", "trace-owner", {"graph-release", "backend-retention"}),
])
def test_mlx_action_keeps_its_backend_and_both_implementation_constraints(slug, action, basis):
    identity = "mlx.mlx.execution." + slug
    _, claims = _read(identity, "mechanism", backend="mlx")
    assert set(claims) == basis
    _, actions = _read(identity, "action", backend="mlx")
    assert set(actions) == {action}
    assert {item["id"] for item in actions[action]["requires"]} == basis
    _, other = _read(identity, "action", backend="cuda")
    assert not other
    for purpose in ("quality", "effect"):
        _read(identity, purpose, expect_absent=True, backend="mlx")


@pytest.mark.parametrize(("slug", "action", "basis", "invariant"), [
    ("zero_overhead_deferred_scheduling", "audit-overlap", {"order", "stale", "default"},
     b"EngineArgs"),
])
def test_deepinfer_actions_preserve_code_preconditions_without_measured_claims(
    slug, action, basis, invariant,
):
    identity = "deepinfer.common.llm." + slug
    body, claims = _read(identity, "mechanism", backend="cuda")
    assert invariant in body
    _, actions = _read(identity, "action", backend="cuda")
    assert {row["id"] for row in actions[action]["requires"]} == basis
    for key in basis:
        assert claims[key]["evidence"]
        for source in claims[key]["evidence"]:
            assert source["commit"] in source["url"]
            assert len(source["content_sha256"]) == 64
    for purpose in ("quality", "effect"):
        _read(identity, purpose, expect_absent=True, backend="cuda")


def test_xdit_allows_zero_warmup_without_promising_quality_or_ascend_support():
    identity = "xdit.cuda.diffusion.parallelism_freshness_and_topology"
    body, items = _read(identity, "mechanism", backend="cuda")
    assert set(items) == {"usp", "cfg", "warmup", "freshness"}
    assert b"warmup_steps=0" in body and b"PixArt" in body
    _, actions = _read(identity, "action", backend="cuda")
    assert [r["id"] for r in actions["qualify-pipeline"]["requires"]] == ["freshness", "warmup"]
    for purpose in ("quality", "effect"):
        _read(identity, purpose, backend="cuda", expect_absent=True)
    body, items = _read(identity, "action", backend="ascend")
    assert not items and b"warmup_steps=0" not in body


def test_edge_dit_actions_follow_the_reviewed_device_and_task():
    identity = "edge_dit.cuda.diffusion.memory_budget_placement"
    target = dict(backend="cuda", hardware="RTX-4090-24GB", model="Qwen-Image-Edit",
                  workload="image-editing-1024x1024")
    unscoped = {"verify-prefetch-level", "expect-explicit-cache-disable"}
    _, actions = _read(identity, "action", **target)
    assert set(actions) == unscoped | {"plan-is-not-quality", "compare-within-budget-class"}
    for field, value in (("model", "FLUX.1-dev"), ("workload", "text-to-video-832x480")):
        _, narrowed = _read(identity, "action", **{**target, field: value})
        assert set(narrowed) == unscoped | {"compare-within-budget-class"}
    _, device_only = _read(identity, "action", backend="cuda", hardware="RTX-4090-24GB")
    assert set(device_only) == unscoped | {"compare-within-budget-class"}
    for label, other in (("hardware", {**target, "hardware": "H100"}),
                         ("backend", {"backend": "cuda"})):
        _, narrowed = _read(identity, "action", **other)
        assert set(narrowed) == unscoped, label
    _, other_backend = _read(identity, "action", **{**target, "backend": "rocm"})
    assert not other_backend


def test_ready_actions_follow_the_reviewed_device_and_task():
    identity = "ready.cuda.llm.recurrent_state_drafting"
    records_root = None
    target = dict(backend="cuda", hardware="NVIDIA-B200", model="Qwen3.8-27B",
                  workload="temperature-0-thinking-block-7", engine="SGLang", dtype="BF16")
    control = {"separate-adaptation-from-state-access"}
    implementation = control | {"trust-only-committed-state",
                "run-only-on-the-verified-engine", "respect-reader-batch-and-block-limits"}
    paper = (b"7.97%", b"8.50%", b"3.16x", b"pretrained")
    body, actions = _read(identity, "action", records_root=records_root, **target)
    assert set(actions) == implementation | {"attribute-speedup-to-the-paper"}
    assert b"7.97%" in body
    device_body, device_only = _read(identity, "action", records_root=records_root,
                                     backend="cuda", hardware="NVIDIA-B200")
    assert set(device_only) == control
    assert all(token not in device_body for token in paper)
    for label, other in (("hardware", {**target, "hardware": "H100"}),
                         ("model", {**target, "model": "Qwen3.8-27B-FP8"}),
                         ("workload", {**target, "workload": "sampling-temperature-0.7"}),
                         ("backend", {"backend": "cuda"})):
        narrowed_body, narrowed = _read(identity, "action", records_root=records_root, **other)
        assert set(narrowed) == (control if label in ("backend", "model") else implementation)
        assert all(token not in narrowed_body for token in paper), label
    _, other_backend = _read(identity, "action", records_root=records_root,
                             **{**target, "backend": "rocm"})
    assert not other_backend
    mechanism, items = _read(identity, "mechanism", records_root=records_root, backend="cuda")
    assert "no-state-control-absent-in-repo" in items
    assert all(token not in mechanism for token in paper)
    summary = ready_record()["summary"]
    assert all(token.decode() not in summary for token in paper)


@pytest.mark.parametrize(("changes", "verdict", "reason"), [
    ({"engine": "vLLM"}, "conflict", "conflict.engine"),
    ({"engine": "any"}, "unknown", "unknown.engine"),
    ({"engine": None}, "unknown", "unknown.engine"),
    ({"model": "another-model"}, "conflict", "conflict.model"),
    ({"model": None}, "unknown", "unknown.model"),
    ({"backend": "rocm"}, "conflict", "conflict.backend"),
    ({"backend": None}, "unknown", "unknown.backend"),
    ({"dtype": "W8A8"}, "conflict", "conflict.dtype"),
])
def test_engine_gate_explains_withheld_actions(changes, verdict, reason):
    identity = "ready.cuda.llm.recurrent_state_drafting"
    records_root = None
    target = dict(backend="cuda", model="Qwen3.8-27B", engine="SGLang", dtype="BF16")
    target.update(changes)
    body, items = _read(identity, "action", records_root=records_root,
                        **{k: v for k, v in target.items() if v})
    warnings = {w["id"]: w for w in json.loads(body)["warnings"]}
    gate = "run-only-on-the-verified-engine"
    assert gate not in items and warnings[gate]["verdict"] == verdict
    assert warnings[gate]["reasons"] == [reason] and "text" not in warnings[gate]
    if changes == {"model": "another-model"}:
        method = "trust-only-committed-state"
        assert method not in items and warnings[method]["verdict"] == "analogue"
        assert warnings[method]["reasons"] == ["analogue.model"]
        assert items["separate-adaptation-from-state-access"]["unrestricted"]["model"]


def test_engine_match_is_a_local_preflight():
    records_root = None
    _, items = _read("ready.cuda.llm.recurrent_state_drafting", "action",
                     records_root=records_root,
                     backend="cuda", engine="SGLang", model="Qwen3.8-27B", dtype="BF16")
    gate = items["run-only-on-the-verified-engine"]
    assert gate["verdict"] == "match" and "prepare_engine.py" in gate["anchor"]
    assert all(word in gate["acceptance"] for word in ("revision", "digest", "checkpoint"))
    assert gate["requires"][0]["when"][-1]["engine"] == "SGLang"
    assert all(source["rechecked_at"] for source in gate["evidence"])
