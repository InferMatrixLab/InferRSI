from __future__ import annotations

import importlib
import sys
from contextlib import nullcontext
from time import monotonic
from types import SimpleNamespace

import pytest

from inferrsi.box.kernel.transaction import class_witness
from inferrsi.box.patch import (
    CompoundPatchSpec,
    PatchSpec,
    edit_summaries,
    install_specs,
    module_key,
)
from inferrsi.box.protocol import (
    BoxError,
    Command,
    Identity,
    PatchHistory,
    decode,
    encode,
    receipt,
    source_hash,
    validate_receipt,
    validate_receipt_header,
)
from inferrsi.box.repos.vllm_omni import (
    FROZEN_MULTISTAGE_PIPELINE,
    MultiStageCoordinator,
    ResidencyWitness,
    StageParticipant,
    StageResetState,
    VersionedStageConnector,
    VllmOmniConfig,
    minimax_h3_disaggregated_profile,
)
from inferrsi.box.repos.vllm_omni.worker import DiffusionWorkerService


def _make_worker(stage_id: int, rank: int = 0):
    parallel = SimpleNamespace(
        data_parallel_size=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        sequence_parallel_size=1,
        ulysses_degree=1,
        ring_degree=1,
        allgather_degree=1,
        cfg_parallel_size=1,
        use_hsdp=False,
    )
    od_config = SimpleNamespace(
        stage_id=stage_id,
        num_gpus=1,
        enforce_eager=True,
        diffusion_use_graph=False,
        enable_cuda_graph=False,
        step_execution=False,
        parallel_config=parallel,
    )
    pipeline = SimpleNamespace(enable_cuda_graph_decode=False, transformer=None)
    return SimpleNamespace(
        rank=rank,
        stage_id=stage_id,
        od_config=od_config,
        device=SimpleNamespace(type="npu", index=stage_id),
        model_runner=SimpleNamespace(pipeline=pipeline),
        synchronize_device=lambda: None,
    )


def _make_service(stage_id: int, pkg: str, rank: int = 0) -> DiffusionWorkerService:
    cfg = VllmOmniConfig(model="MiniMax-H3", stage_id=stage_id, module_prefixes=(f"{pkg}.",))
    backend = SimpleNamespace(
        validate_worker=lambda worker, config: None,
        device_context=lambda worker: nullcontext(),
        synchronize=lambda worker: None,
    )
    identity = Identity(
        f"inst-s{stage_id}-r{rank}", "lease-ms", f"stage{stage_id}-rank{rank}", 0, "act-0"
    )
    return DiffusionWorkerService(_make_worker(stage_id, rank=rank), backend, cfg, identity)


def test_patch_spec_stage_and_model_role_uniqueness_without_overloading_role():
    e0 = PatchSpec(
        patch_id="p-ms",
        module="vllm_omni.shared.layer",
        instance_id="inst-ms",
        generation=0,
        base_hash="abc",
        targets=("forward",),
        source="def forward(x): return x + 1\n",
        role="worker",
        stage_id=0,
        model_role="ar_encoder",
    )
    e1 = PatchSpec(
        patch_id="p-ms",
        module="vllm_omni.shared.layer",
        instance_id="inst-ms",
        generation=0,
        base_hash="abc",
        targets=("forward",),
        source="def forward(x): return x + 2\n",
        role="worker",
        stage_id=1,
        model_role="dit_diffusion",
    )
    compound = CompoundPatchSpec(patch_id="p-ms", edits=(e0, e1))
    patch_id, edits = install_specs(compound.payload())
    assert patch_id == "p-ms"
    assert len(edits) == 2
    assert edits[0].role == "worker" and edits[1].role == "worker"
    assert (edits[0].stage_id, edits[0].model_role) == (0, "ar_encoder")
    assert (edits[1].stage_id, edits[1].model_role) == (1, "dit_diffusion")

    summaries = edit_summaries(edits)
    assert summaries[0]["module"] == "stage0:ar_encoder:worker:vllm_omni.shared.layer"
    assert summaries[1]["module"] == "stage1:dit_diffusion:worker:vllm_omni.shared.layer"
    assert summaries[0]["stage_id"] == 0 and summaries[0]["model_role"] == "ar_encoder"
    assert summaries[1]["stage_id"] == 1 and summaries[1]["model_role"] == "dit_diffusion"

    # Duplicate (stage_id, model_role, role, module) still fails closed.
    dup = CompoundPatchSpec(patch_id="p-ms", edits=(e0, e0))
    with pytest.raises(BoxError) as dup_exc:
        install_specs(dup.payload())
    assert dup_exc.value.code == "invalid_request"

    # Partial addressing (stage_id without model_role) fails closed.
    bad_payload = e0.payload()
    del bad_payload["model_role"]
    with pytest.raises(BoxError) as half_exc:
        PatchSpec.parse(bad_payload)
    assert half_exc.value.code == "invalid_request"

    # Single-stage PatchSpec omits stage_id/model_role and preserves legacy module_key.
    legacy = PatchSpec(
        patch_id="p-legacy",
        module="vllm_omni.shared.layer",
        instance_id="inst-0",
        generation=0,
        base_hash="abc",
        targets=("forward",),
        source="def forward(x): return x\n",
    )
    assert "stage_id" not in legacy.payload()
    assert "model_role" not in legacy.payload()
    assert module_key("worker", legacy.module) == "vllm_omni.shared.layer"


def test_minimax_h3_route_admission_and_fail_closed_routes():
    profile = minimax_h3_disaggregated_profile()
    assert profile.name == FROZEN_MULTISTAGE_PIPELINE
    assert profile.connector_kind == "SharedMemoryConnector"

    for method, path in (
        ("POST", "/v1/videos/sync"),
        ("GET", "/v1/models"),
        ("GET", "/health"),
        ("GET", "/version"),
        ("GET", "/load"),
        ("GET", "/ping"),
    ):
        assert profile.admit_route("http", method, path) == (True, 200)

    # Async video, speech/audio, chat, and unknown routes fail closed with 404.
    for method, path in (
        ("POST", "/v1/videos"),
        ("POST", "/v1/audio/speech"),
        ("POST", "/v1/chat/completions"),
        ("DELETE", "/v1/videos/sync"),
        ("GET", "/v1/unknown"),
    ):
        assert profile.admit_route("http", method, path) == (False, 404)

    # WebSocket routes fail closed with 1008.
    assert profile.admit_route("websocket", "GET", "/v1/realtime") == (False, 1008)


def test_multistage_atomic_commit_residency_reset_and_delayed_chunk_isolation(
    tmp_path, monkeypatch
):
    pkg = "omni_multistage_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    ar_mod = importlib.import_module(f"{pkg}.ar")
    dit_mod = importlib.import_module(f"{pkg}.dit")

    try:
        profile = minimax_h3_disaggregated_profile()
        svc0 = _make_service(0, pkg)
        svc1 = _make_service(1, pkg)
        residency_state = {
            0: ResidencyWitness(0, "ar_encoder", 0, 1000, "ar-inst-1", "wt-ar-1"),
            1: ResidencyWitness(1, "dit_diffusion", 0, 1001, "dit-inst-1", "wt-dit-1"),
        }
        state0 = StageResetState(
            0,
            "ar_encoder",
            has_kv_cache=True,
            stage_buffers={"prompt_embeds": [1, 2]},
            kv_cache={"req-0": "kv-block"},
            rng_seed=0,
            rng_step=7,
        )
        state1 = StageResetState(
            1,
            "dit_diffusion",
            has_kv_cache=False,
            stage_buffers={"latents": [3, 4]},
            rng_seed=0,
            rng_step=12,
        )
        p0 = StageParticipant(0, "ar_encoder", 0, svc0, lambda: residency_state[0], state0)
        p1 = StageParticipant(1, "dit_diffusion", 0, svc1, lambda: residency_state[1], state1)
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1",
            src_stage_id=0,
            dst_stage_id=1,
            connector_kind="SharedMemoryConnector",
            generation=0,
        )
        coord = MultiStageCoordinator(
            profile,
            [p0, p1],
            [conn],
            Identity("pipe-1", "lease-pipe", "pipeline", 0, "act-0"),
        )
        boot = coord.boot()
        assert boot["residency"]["matched"] is True

        # Send a chunk in generation 0 that will be delayed until after generation 1 activates.
        delayed_chunk = conn.send({"hidden": "gen0-tensor"})
        assert delayed_chunk.generation == 0

        # PR-1 scope gate: simultaneous multi-stage activation is refused (reserved for PR-2).
        e0 = PatchSpec(
            patch_id="p-ar-only",
            module=f"{pkg}.ar",
            instance_id="pipe-1",
            generation=0,
            base_hash=source_hash(base_ar),
            targets=("encode_step",),
            source=base_ar.replace("+ 1", "+ 10"),
            stage_id=0,
            model_role="ar_encoder",
        )
        e1 = PatchSpec(
            patch_id="p-both",
            module=f"{pkg}.dit",
            instance_id="pipe-1",
            generation=0,
            base_hash=source_hash(base_dit),
            targets=("denoise_step",),
            source=base_dit.replace("* 2", "* 3"),
            stage_id=1,
            model_role="dit_diffusion",
        )
        compound_two_stages = CompoundPatchSpec(
            patch_id="p-both",
            edits=(
                PatchSpec(
                    patch_id="p-both",
                    module=f"{pkg}.ar",
                    instance_id="pipe-1",
                    generation=0,
                    base_hash=source_hash(base_ar),
                    targets=("encode_step",),
                    source=base_ar.replace("+ 1", "+ 10"),
                    stage_id=0,
                    model_role="ar_encoder",
                ),
                e1,
            ),
        )
        multi_refused = coord.execute_install(
            Command(
                "install",
                "tx-multi",
                "tx-multi",
                monotonic() + 30.0,
                coord.identity,
                compound_two_stages.payload(),
            )
        )
        assert multi_refused["code"] == "invalid_request"
        assert multi_refused["phase"] == "rejected"
        assert coord.pipeline_generation == 0

        # Non-worker roles (core / all) are refused in PR-1 before prepare/commit.
        for bad_role in ("core", "all"):
            bad_role_edit = PatchSpec(
                patch_id=f"p-{bad_role}",
                module=f"{pkg}.ar",
                instance_id="pipe-1",
                generation=0,
                base_hash=source_hash(base_ar),
                targets=("encode_step",),
                source=base_ar.replace("+ 1", "+ 10"),
                role=bad_role,
                stage_id=0,
                model_role="ar_encoder",
            )
            role_res = coord.execute_install(
                Command(
                    "install",
                    f"tx-{bad_role}",
                    f"tx-{bad_role}",
                    monotonic() + 30.0,
                    coord.identity,
                    bad_role_edit.payload(),
                )
            )
            assert role_res["code"] == "invalid_request"
            assert role_res["phase"] == "rejected"

        # In-flight work blocks drain with unsafe_point.
        p0.in_flight = 1
        blocked_cmd = Command(
            "install",
            "tx-blocked",
            "tx-blocked",
            monotonic() + 30.0,
            coord.identity,
            e0.payload(),
        )
        blocked = coord.execute_install(blocked_cmd)
        assert blocked["code"] == "unsafe_point"
        p0.in_flight = 0

        # Residency drift fails closed with binding_mismatch.
        residency_state[1] = ResidencyWitness(
            1, "dit_diffusion", 0, 1001, "dit-inst-1", "wt-DRIFT"
        )
        drift_cmd = Command(
            "install",
            "tx-drift",
            "tx-drift",
            monotonic() + 30.0,
            coord.identity,
            e0.payload(),
        )
        drift = coord.execute_install(drift_cmd)
        assert drift["code"] == "binding_mismatch"
        assert "weight_storage_id" in drift["details"]["reason"]
        residency_state[1] = ResidencyWitness(
            1, "dit_diffusion", 0, 1001, "dit-inst-1", "wt-dit-1"
        )

        # Successful single-target-stage install + versioned buffer/KV/connector/RNG reset.
        ok_cmd = Command(
            "install",
            "tx-ok",
            "tx-ok",
            monotonic() + 30.0,
            coord.identity,
            e0.payload(),
        )
        ok = coord.execute_install(ok_cmd)
        assert ok["code"] == "ok"
        assert ok["phase"] == "committed"
        assert coord.pipeline_generation == 1
        assert ar_mod.encode_step(5) == 15
        assert dit_mod.denoise_step(5) == 10
        assert state0.stage_buffers == {} and state0.kv_cache == {} and state0.rng_step == 0
        assert state1.stage_buffers == {} and state1.rng_step == 0
        assert conn.generation == 1
        assert ok["details"]["reset"]["connectors"][0]["dropped_chunks"] == 1
        assert ok["details"]["residency"]["matched"] is True

        # Gen-1 chunk delivers cleanly.
        fresh_chunk = conn.send({"hidden": "gen1-tensor"})
        assert coord.deliver_connector_chunk("shm_stage0_to_stage1", fresh_chunk) == {
            "hidden": "gen1-tensor"
        }

        # Delayed cross-generation chunk from generation 0 fails closed and isolates pipeline.
        with pytest.raises(BoxError) as stale_exc:
            coord.deliver_connector_chunk("shm_stage0_to_stage1", delayed_chunk)
        assert stale_exc.value.code == "in_doubt"
        assert "stale_generation" in str(stale_exc.value)
        assert coord.isolated is True
        assert coord.admit_public_request("http", "POST", "/v1/videos/sync") == (False, 503)
        assert coord.admit_public_request("http", "GET", "/health") == (True, 200)
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_partial_commit_rollback_and_unrecoverable_isolation(tmp_path, monkeypatch):
    pkg = "omni_multistage_rb_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    ar_mod = importlib.import_module(f"{pkg}.ar")
    importlib.import_module(f"{pkg}.dit")

    try:
        profile = minimax_h3_disaggregated_profile(encoder_ranks=2, dit_ranks=1)
        svc0_r0 = _make_service(0, pkg, rank=0)
        svc0_r1 = _make_service(0, pkg, rank=1)
        svc1 = _make_service(1, pkg, rank=0)
        p0_r0 = StageParticipant(
            0,
            "ar_encoder",
            0,
            svc0_r0,
            lambda: ResidencyWitness(0, "ar_encoder", 0, 2000, "ar-0", "wt-0"),
            StageResetState(0, "ar_encoder", has_kv_cache=True),
        )
        p0_r1 = StageParticipant(
            0,
            "ar_encoder",
            1,
            svc0_r1,
            lambda: ResidencyWitness(0, "ar_encoder", 1, 2001, "ar-1", "wt-0b"),
            StageResetState(0, "ar_encoder", has_kv_cache=True),
        )
        p1 = StageParticipant(
            1,
            "dit_diffusion",
            0,
            svc1,
            lambda: ResidencyWitness(1, "dit_diffusion", 0, 2002, "dit-1", "wt-1"),
            StageResetState(1, "dit_diffusion", has_kv_cache=False),
        )
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        coord = MultiStageCoordinator(
            profile,
            [p0_r0, p0_r1, p1],
            [conn],
            Identity("pipe-rb", "lease-rb", "pipeline", 0, "act-0"),
        )
        coord.boot()

        # Inject commit failure on stage-0 rank 1; rank 0 must roll back cleanly.
        orig_commit_r1 = svc0_r1.group_commit

        def _fail_commit(_cmd):
            raise RuntimeError("stage0 rank1 commit boom")

        svc0_r1.group_commit = _fail_commit

        edit_gen0 = PatchSpec(
            patch_id="p-rb",
            module=f"{pkg}.ar",
            instance_id="pipe-rb",
            generation=0,
            base_hash=source_hash(base_ar),
            targets=("encode_step",),
            source=base_ar.replace("+ 1", "+ 99"),
            stage_id=0,
            model_role="ar_encoder",
        )
        rb = coord.execute_install(
            Command(
                "install",
                "tx-rb",
                "tx-rb",
                monotonic() + 30.0,
                coord.identity,
                edit_gen0.payload(),
            )
        )
        assert rb["code"] == "rolled_back"
        assert rb["phase"] == "rolled_back"
        assert rb["identity"]["generation"] == coord.pipeline_generation == conn.generation == 1
        assert ar_mod.encode_step(5) == 6
        assert coord.isolated is False
        # Next command and connector agree on generation 1.
        c1 = conn.send({"ok": True})
        assert c1.generation == coord.identity.generation == 1
        assert coord.deliver_connector_chunk("shm_stage0_to_stage1", c1) == {"ok": True}

        # Inject rollback failure on rank 0 too -> pipeline must isolate with in_doubt.
        def _fail_rb(_cmd):
            raise RuntimeError("stage0 rank0 rollback boom")

        svc0_r0.group_rollback = _fail_rb
        edit_gen1 = PatchSpec(
            patch_id="p-rb",
            module=f"{pkg}.ar",
            instance_id="pipe-rb",
            generation=coord.identity.generation,
            base_hash=source_hash(base_ar),
            targets=("encode_step",),
            source=base_ar.replace("+ 1", "+ 99"),
            stage_id=0,
            model_role="ar_encoder",
        )
        iso = coord.execute_install(
            Command(
                "install",
                "tx-iso",
                "tx-iso",
                monotonic() + 30.0,
                coord.identity,
                edit_gen1.payload(),
            )
        )
        assert iso["code"] == "in_doubt"
        assert iso["phase"] == "in_doubt"
        assert coord.isolated is True
        svc0_r1.group_commit = orig_commit_r1
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_connector_tensor_like_payload_and_drain_deadline_receipt():
    class _TensorLike:
        def __eq__(self, _other):
            raise RuntimeError("Boolean value of Tensor with more than one element is ambiguous")

    conn = VersionedStageConnector("shm_0_1", src_stage_id=0, dst_stage_id=1, generation=0)
    t1 = _TensorLike()
    t2 = _TensorLike()
    c1 = conn.send({"hidden": t1})
    c2 = conn.send({"hidden": t2})
    assert conn.receive(c1)["hidden"] is t1
    # Second chunk remains buffered and is counted accurately on reset.
    reset_info = conn.reset(1)
    assert reset_info["dropped_chunks"] == 1
    assert c2.generation == 0

    # Expired deadline settles with deadline_exceeded receipt instead of raising TimeoutError.
    profile = minimax_h3_disaggregated_profile()
    svc0 = SimpleNamespace(endpoint=SimpleNamespace(identity=Identity("i0", "l", "s0", 0, "a0")))
    svc1 = SimpleNamespace(endpoint=SimpleNamespace(identity=Identity("i1", "l", "s1", 0, "a0")))
    p0 = StageParticipant(
        0,
        "ar_encoder",
        0,
        svc0,
        lambda: ResidencyWitness(0, "ar_encoder", 0, 10, "ar", "wt0"),
        StageResetState(0, "ar_encoder", has_kv_cache=True),
    )
    p1 = StageParticipant(
        1,
        "dit_diffusion",
        0,
        svc1,
        lambda: ResidencyWitness(1, "dit_diffusion", 0, 11, "dit", "wt1"),
        StageResetState(1, "dit_diffusion", has_kv_cache=False),
    )
    conn2 = VersionedStageConnector(
        "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
    )
    coord = MultiStageCoordinator(
        profile, [p0, p1], [conn2], Identity("pipe-to", "lease-to", "pipeline", 0, "act-0")
    )
    coord.boot()
    expired = Command("reset_state", "tx-exp", "tx-exp", monotonic() - 1.0, coord.identity, {})
    res = coord.execute_reset(expired)
    assert res["code"] == "deadline_exceeded"
    assert coord.draining is False


def test_single_target_install_uninstall_and_post_commit_residency_drift(tmp_path, monkeypatch):
    pkg = "omni_multistage_uninst_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    ar_mod = importlib.import_module(f"{pkg}.ar")

    try:
        profile = minimax_h3_disaggregated_profile()
        svc0 = _make_service(0, pkg)
        svc1 = _make_service(1, pkg)
        dit_probes = {"count": 0, "drift_after": None}

        def _dit_witness() -> ResidencyWitness:
            dit_probes["count"] += 1
            if (
                dit_probes["drift_after"] is not None
                and dit_probes["count"] > dit_probes["drift_after"]
            ):
                return ResidencyWitness(1, "dit_diffusion", 0, 3001, "dit-1", "wt-DRIFT")
            return ResidencyWitness(1, "dit_diffusion", 0, 3001, "dit-1", "wt-dit-ok")

        p0 = StageParticipant(
            0,
            "ar_encoder",
            0,
            svc0,
            lambda: ResidencyWitness(0, "ar_encoder", 0, 3000, "ar-1", "wt-ar-ok"),
            StageResetState(0, "ar_encoder", has_kv_cache=True),
        )
        p1 = StageParticipant(
            1,
            "dit_diffusion",
            0,
            svc1,
            _dit_witness,
            StageResetState(1, "dit_diffusion", has_kv_cache=False),
        )
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        coord = MultiStageCoordinator(
            profile, [p0, p1], [conn], Identity("pipe-u", "lease-u", "pipeline", 0, "act-0")
        )
        coord.boot()

        # Single-target install on stage 0 only, then uninstall restoring baseline + both witnesses.
        e0 = PatchSpec(
            patch_id="p-ar-only",
            module=f"{pkg}.ar",
            instance_id="pipe-u",
            generation=0,
            base_hash=source_hash(base_ar),
            targets=("encode_step",),
            source=base_ar.replace("+ 1", "+ 7"),
            stage_id=0,
            model_role="ar_encoder",
        )
        inst_res = coord.execute_install(
            Command("install", "tx-i1", "tx-i1", monotonic() + 30.0, coord.identity, e0.payload())
        )
        assert inst_res["code"] == "ok"
        assert ar_mod.encode_step(5) == 12
        assert len(inst_res["details"]["residency"]["participants"]) == 2

        # Duplicate patch_id must be refused without overwriting tracked stages.
        dup_e0 = PatchSpec(
            patch_id="p-ar-only",
            module=f"{pkg}.ar",
            instance_id="pipe-u",
            generation=coord.identity.generation,
            base_hash=source_hash(base_ar.replace("+ 1", "+ 7")),
            targets=("encode_step",),
            source=base_ar.replace("+ 1", "+ 99"),
            stage_id=0,
            model_role="ar_encoder",
        )
        dup_res = coord.execute_install(
            Command(
                "install",
                "tx-dup",
                "tx-dup",
                monotonic() + 30.0,
                coord.identity,
                dup_e0.payload(),
            )
        )
        assert dup_res["code"] == "invalid_request"
        assert ar_mod.encode_step(5) == 12

        uninst_res = coord.execute_uninstall(
            Command(
                "uninstall",
                "tx-u1",
                "tx-u1",
                monotonic() + 30.0,
                coord.identity,
                {"patch_id": "p-ar-only"},
            )
        )
        assert uninst_res["code"] == "ok"
        assert ar_mod.encode_step(5) == 6
        assert coord.pipeline_generation == coord.identity.generation == 2
        participants = uninst_res["details"]["residency"]["participants"]
        assert [p["model_role"] for p in participants] == ["ar_encoder", "dit_diffusion"]
        assert participants[1]["weight_storage_id"] == "wt-dit-ok"

        # Post-commit residency drift rolls back stage 0 and isolates pipeline with in_doubt.
        dit_probes["drift_after"] = dit_probes["count"] + 1
        e0_drift = PatchSpec(
            patch_id="p-ar-drift",
            module=f"{pkg}.ar",
            instance_id="pipe-u",
            generation=coord.identity.generation,
            base_hash=source_hash(base_ar),
            targets=("encode_step",),
            source=base_ar.replace("+ 1", "+ 50"),
            stage_id=0,
            model_role="ar_encoder",
        )
        drift_res = coord.execute_install(
            Command(
                "install",
                "tx-d1",
                "tx-d1",
                monotonic() + 30.0,
                coord.identity,
                e0_drift.payload(),
            )
        )
        assert drift_res["code"] == "in_doubt"
        assert coord.isolated is True
        assert ar_mod.encode_step(5) == 6
    finally:
        for name in (pkg, f"{pkg}.ar"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_reconstructed_connector_chunk_delivery_reports_zero_drops_on_reset():
    conn = VersionedStageConnector(
        "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
    )
    sent = conn.send({"latent": [1, 2, 3]})
    reconstructed = type(sent)(
        connector_id=sent.connector_id,
        src_stage_id=sent.src_stage_id,
        dst_stage_id=sent.dst_stage_id,
        generation=sent.generation,
        payload=sent.payload,
        transfer_id=sent.transfer_id,
    )
    assert reconstructed is not sent
    assert conn.receive(reconstructed) == {"latent": [1, 2, 3]}
    reset_info = conn.reset(1)
    assert reset_info["dropped_chunks"] == 0


def test_multistage_receipt_protocol_validation_and_prepare_timeout_recovery(tmp_path, monkeypatch):
    from inferrsi.box.protocol import PatchHistory, encode, validate_receipt

    pkg = "omni_multistage_proto_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    ar_mod = importlib.import_module(f"{pkg}.ar")
    dit_mod = importlib.import_module(f"{pkg}.dit")

    try:
        # 1. Stage-0 rank-1 prepare TimeoutError cancels rank-0 prepared state cleanly.
        profile_2r = minimax_h3_disaggregated_profile(encoder_ranks=2, dit_ranks=1)
        svc0_r0 = _make_service(0, pkg, rank=0)
        svc0_r1 = _make_service(0, pkg, rank=1)
        svc1_2r = _make_service(1, pkg, rank=0)
        coord_2r = MultiStageCoordinator(
            profile_2r,
            [
                StageParticipant(
                    0,
                    "ar_encoder",
                    0,
                    svc0_r0,
                    lambda: ResidencyWitness(0, "ar_encoder", 0, 4100, "ar-0", "wt-0"),
                    StageResetState(0, "ar_encoder", has_kv_cache=True),
                ),
                StageParticipant(
                    0,
                    "ar_encoder",
                    1,
                    svc0_r1,
                    lambda: ResidencyWitness(0, "ar_encoder", 1, 4101, "ar-1", "wt-0b"),
                    StageResetState(0, "ar_encoder", has_kv_cache=True),
                ),
                StageParticipant(
                    1,
                    "dit_diffusion",
                    0,
                    svc1_2r,
                    lambda: ResidencyWitness(1, "dit_diffusion", 0, 4102, "dit-1", "wt-1"),
                    StageResetState(1, "dit_diffusion", has_kv_cache=False),
                ),
            ],
            [
                VersionedStageConnector(
                    "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
                )
            ],
            Identity("pipe-to-2r", "lease-to-2r", "pipeline", 0, "act-0"),
        )
        coord_2r.boot()

        def _timeout_prepare(_cmd):
            raise TimeoutError("stage0 rank1 prepare timed out")

        svc0_r1.prepare = _timeout_prepare
        edit_2r = PatchSpec(
            patch_id="p-proto-to",
            module=f"{pkg}.ar",
            instance_id="pipe-to-2r",
            generation=0,
            base_hash=source_hash(base_ar),
            targets=("encode_step",),
            source=base_ar.replace("+ 1", "+ 4"),
            stage_id=0,
            model_role="ar_encoder",
        )
        cmd_to = Command(
            "install", "tx-to", "tx-to", monotonic() + 30.0, coord_2r.identity, edit_2r.payload()
        )
        res_to = coord_2r.execute_install(cmd_to)
        assert res_to["code"] == "deadline_exceeded"
        assert res_to["phase"] == "rejected"
        assert svc0_r0.prepared is None
        assert coord_2r.isolated is False
        validate_receipt(cmd_to, encode(res_to), {}, {}, coord_2r.reset_items)

        # 2. Single-target-stage install / reset / stale-gen / uninstall round-trip through
        # shared Box validate_receipt().
        profile = minimax_h3_disaggregated_profile()
        svc0 = _make_service(0, pkg)
        svc1 = _make_service(1, pkg)
        p0 = StageParticipant(
            0,
            "ar_encoder",
            0,
            svc0,
            lambda: ResidencyWitness(0, "ar_encoder", 0, 4000, "ar-1", "wt-0"),
            StageResetState(0, "ar_encoder", has_kv_cache=True),
        )
        p1 = StageParticipant(
            1,
            "dit_diffusion",
            0,
            svc1,
            lambda: ResidencyWitness(1, "dit_diffusion", 0, 4001, "dit-1", "wt-1"),
            StageResetState(1, "dit_diffusion", has_kv_cache=False),
        )
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        coord = MultiStageCoordinator(
            profile, [p0, p1], [conn], Identity("pipe-proto", "lease-proto", "pipeline", 0, "act-0")
        )
        coord.boot()

        # Prepare timeout on single-rank target also settles cleanly and allows immediate retry.
        orig_prepare0 = svc0.prepare
        svc0.prepare = _timeout_prepare
        edit0 = PatchSpec(
            patch_id="p-proto-1",
            module=f"{pkg}.ar",
            instance_id="pipe-proto",
            generation=0,
            base_hash=source_hash(base_ar),
            targets=("encode_step",),
            source=base_ar.replace("+ 1", "+ 4"),
            stage_id=0,
            model_role="ar_encoder",
        )
        cmd_to_single = Command(
            "install", "tx-to-s", "tx-to-s", monotonic() + 30.0, coord.identity, edit0.payload()
        )
        res_to_single = coord.execute_install(cmd_to_single)
        assert res_to_single["code"] == "deadline_exceeded"
        assert res_to_single["phase"] == "rejected"
        assert svc0.prepared is None
        assert coord.isolated is False

        svc0.prepare = orig_prepare0
        cmd_ok = Command(
            "install", "tx-ok", "tx-ok", monotonic() + 30.0, coord.identity, edit0.payload()
        )
        res_ok = coord.execute_install(cmd_ok)
        assert res_ok["code"] == "ok"
        assert res_ok["phase"] == "committed"
        validated_ok, id_after_install = validate_receipt(
            cmd_ok, encode(res_ok), {}, {}, coord.reset_items
        )
        assert id_after_install == coord.identity
        assert ar_mod.encode_step(2) == 6
        assert dit_mod.denoise_step(2) == 4

        known_after_install = {
            k: (validated_ok["details"]["source_hashes"][k], validated_ok["details"]["bindings"][k])
            for k in validated_ok["details"]["bindings"]
        }
        ar_key = module_key("worker", f"{pkg}.ar", stage_id=0, model_role="ar_encoder")
        patches_state = {
            "p-proto-1": PatchHistory(
                previous={ar_key: (source_hash(base_ar), None)},
                targets={ar_key: ("encode_step",)},
            )
        }

        # 2. Stale-generation queued command is rejected after execute_reset advances generation.
        gen1_identity = coord.identity
        queued_stale_install = Command(
            "install",
            "tx-stale-q",
            "tx-stale-q",
            monotonic() + 30.0,
            gen1_identity,
            PatchSpec(
                patch_id="p-stale",
                module=f"{pkg}.ar",
                instance_id="pipe-proto",
                generation=gen1_identity.generation,
                base_hash=source_hash(base_ar.replace("+ 1", "+ 4")),
                targets=("encode_step",),
                source=base_ar.replace("+ 1", "+ 9"),
                stage_id=0,
                model_role="ar_encoder",
            ).payload(),
        )
        cmd_reset = Command(
            "reset_state", "tx-rst", "tx-rst", monotonic() + 30.0, coord.identity, {}
        )
        res_reset = coord.execute_reset(cmd_reset)
        assert res_reset["code"] == "ok"
        assert res_reset["phase"] == "committed"
        validate_receipt(
            cmd_reset, encode(res_reset), patches_state, known_after_install, coord.reset_items
        )

        # Queued install, uninstall, and reset commands from pre-reset generation are rejected
        # with protocol-valid stale_instance receipts without resetting active buffers.
        chunk_gen2 = conn.send({"after": "reset"})
        res_stale = coord.execute_install(queued_stale_install)
        assert res_stale["code"] == "stale_instance"
        assert res_stale["phase"] == "rejected"
        assert res_stale["details"]["active_generation"] == coord.identity.generation
        validate_receipt(
            queued_stale_install,
            encode(res_stale),
            patches_state,
            known_after_install,
            coord.reset_items,
        )

        queued_stale_uninstall = Command(
            "uninstall",
            "tx-stale-un",
            "tx-stale-un",
            monotonic() + 30.0,
            gen1_identity,
            {"patch_id": "p-proto-1"},
        )
        res_stale_un = coord.execute_uninstall(queued_stale_uninstall)
        assert res_stale_un["code"] == "stale_instance"
        assert res_stale_un["phase"] == "rejected"
        validate_receipt(
            queued_stale_uninstall,
            encode(res_stale_un),
            patches_state,
            known_after_install,
            coord.reset_items,
        )

        queued_stale_reset = Command(
            "reset_state",
            "tx-stale-rst",
            "tx-stale-rst",
            monotonic() + 30.0,
            gen1_identity,
            {},
        )
        res_stale_rst = coord.execute_reset(queued_stale_reset)
        assert res_stale_rst["code"] == "stale_instance"
        assert res_stale_rst["phase"] == "rejected"
        validate_receipt(
            queued_stale_reset,
            encode(res_stale_rst),
            patches_state,
            known_after_install,
            coord.reset_items,
        )

        assert coord.deliver_connector_chunk("shm_stage0_to_stage1", chunk_gen2) == {
            "after": "reset"
        }

        # Stale-generation edit inside a fresh-identity command fails with base_mismatch.
        bad_edit_cmd = Command(
            "install",
            "tx-bad-gen",
            "tx-bad-gen",
            monotonic() + 30.0,
            coord.identity,
            PatchSpec(
                patch_id="p-bad-gen",
                module=f"{pkg}.ar",
                instance_id="pipe-proto",
                generation=0,
                base_hash=source_hash(base_ar.replace("+ 1", "+ 4")),
                targets=("encode_step",),
                source=base_ar.replace("+ 1", "+ 9"),
                stage_id=0,
                model_role="ar_encoder",
            ).payload(),
        )
        res_bad_gen = coord.execute_install(bad_edit_cmd)
        assert res_bad_gen["code"] == "base_mismatch"
        assert res_bad_gen["phase"] == "rejected"
        validate_receipt(
            bad_edit_cmd,
            encode(res_bad_gen),
            patches_state,
            known_after_install,
            coord.reset_items,
        )

        # 3. Uninstall validates through shared protocol validate_receipt.
        cmd_un = Command(
            "uninstall",
            "tx-un",
            "tx-un",
            monotonic() + 30.0,
            coord.identity,
            {"patch_id": "p-proto-1"},
        )
        res_un = coord.execute_uninstall(cmd_un)
        assert res_un["code"] == "ok"
        assert res_un["phase"] == "committed"
        validate_receipt(
            cmd_un, encode(res_un), patches_state, known_after_install, coord.reset_items
        )
        assert ar_mod.encode_step(2) == 3
        assert dit_mod.denoise_step(2) == 4

        # 4. Proof-collection failure after commit rolls back and isolates with in_doubt.
        orig_collect = coord._collect_module_proofs

        def _fail_collect(**_kwargs):
            raise BoxError("binding_mismatch", "injected proof collection failure")

        coord._collect_module_proofs = _fail_collect
        try:
            edit_fail_proof = PatchSpec(
                patch_id="p-proof-fail",
                module=f"{pkg}.ar",
                instance_id="pipe-proto",
                generation=coord.identity.generation,
                base_hash=source_hash(base_ar),
                targets=("encode_step",),
                source=base_ar.replace("+ 1", "+ 33"),
                stage_id=0,
                model_role="ar_encoder",
            )
            res_pf = coord.execute_install(
                Command(
                    "install",
                    "tx-pf",
                    "tx-pf",
                    monotonic() + 30.0,
                    coord.identity,
                    edit_fail_proof.payload(),
                )
            )
        finally:
            coord._collect_module_proofs = orig_collect
        assert res_pf["code"] == "in_doubt"
        assert res_pf["phase"] == "in_doubt"
        assert coord.isolated is True
        assert ar_mod.encode_step(2) == 3
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_reenrollment_rejects_mismatched_connector_generation(tmp_path, monkeypatch):
    """Re-enrolling at generation > 0 rejects a generation-0 connector and isolates stale chunks."""
    pkg = "omni_multistage_reenroll_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)

    try:
        profile = minimax_h3_disaggregated_profile()
        svc0 = _make_service(0, pkg)
        svc1 = _make_service(1, pkg)
        state0 = StageResetState(0, "ar_encoder", has_kv_cache=True)
        state1 = StageResetState(1, "dit_diffusion", has_kv_cache=False)
        p0 = StageParticipant(
            0,
            "ar_encoder",
            0,
            svc0,
            lambda: ResidencyWitness(0, "ar_encoder", 0, 5000, "ar-1", "wt-0"),
            state0,
        )
        p1 = StageParticipant(
            1,
            "dit_diffusion",
            0,
            svc1,
            lambda: ResidencyWitness(1, "dit_diffusion", 0, 5001, "dit-1", "wt-1"),
            state1,
        )
        conn0 = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        coord = MultiStageCoordinator(
            profile,
            [p0, p1],
            [conn0],
            Identity("pipe-re", "lease-re", "pipeline", 0, "act-0"),
        )
        coord.boot()

        pre_reset_chunk = conn0.send({"latent": "gen0-payload"})
        assert pre_reset_chunk.generation == 0

        res_reset = coord.execute_reset(
            Command("reset_state", "tx-r1", "tx-r1", monotonic() + 30.0, coord.identity, {})
        )
        assert res_reset["code"] == "ok"
        gen1_identity = coord.identity
        assert gen1_identity.generation == 1
        assert state0.generation == 1 and state1.generation == 1

        # Fresh connector defaulting to generation 0 must be rejected at enrollment.
        stale_conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1
        )
        assert stale_conn.generation == 0
        with pytest.raises(BoxError) as exc_info:
            MultiStageCoordinator(profile, [p0, p1], [stale_conn], gen1_identity)
        assert exc_info.value.code == "restart_required"
        assert "generation" in str(exc_info.value)

        # Reversed connector edge (1 -> 0 instead of 0 -> 1) must be rejected at enrollment.
        reversed_conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=1, dst_stage_id=0, generation=1
        )
        with pytest.raises(BoxError) as rev_exc:
            MultiStageCoordinator(profile, [p0, p1], [reversed_conn], gen1_identity)
        assert rev_exc.value.code == "restart_required"
        assert "endpoints" in str(rev_exc.value)

        # Lagging participant reset-state generation must be rejected at enrollment.
        synced_conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=1
        )
        lagging_p0 = StageParticipant(
            0,
            "ar_encoder",
            0,
            svc0,
            lambda: ResidencyWitness(0, "ar_encoder", 0, 5000, "ar-1", "wt-0"),
            StageResetState(0, "ar_encoder", has_kv_cache=True, generation=0),
        )
        with pytest.raises(BoxError) as lag_exc:
            MultiStageCoordinator(profile, [lagging_p0, p1], [synced_conn], gen1_identity)
        assert lag_exc.value.code == "restart_required"
        assert "reset state generation" in str(lag_exc.value)

        # Mismatched connector_kind (QueueConnector vs SharedMemoryConnector) must be rejected.
        wrong_kind_conn = VersionedStageConnector(
            "shm_stage0_to_stage1",
            src_stage_id=0,
            dst_stage_id=1,
            connector_kind="QueueConnector",
            generation=1,
        )
        with pytest.raises(BoxError) as kind_exc:
            MultiStageCoordinator(profile, [p0, p1], [wrong_kind_conn], gen1_identity)
        assert kind_exc.value.code == "restart_required"
        assert "connector_kind" in str(kind_exc.value)

        # Fully aligned control (both ranks + forward 0->1 connector at gen 1) enrolls, admits
        # sync video traffic, and isolates on the delayed gen-0 chunk.
        coord_re = MultiStageCoordinator(profile, [p0, p1], [synced_conn], gen1_identity)
        boot_re = coord_re.boot()
        assert boot_re["generation"] == 1
        assert coord_re.admit_public_request("http", "POST", "/v1/videos/sync") == (True, 200)
        with pytest.raises(BoxError) as stale_exc:
            coord_re.deliver_connector_chunk("shm_stage0_to_stage1", pre_reset_chunk)
        assert stale_exc.value.code == "in_doubt"
        assert coord_re.isolated is True
    finally:
        for name in (pkg, f"{pkg}.ar"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_enrollment_enforces_has_kv_cache_and_reset_clears_kv_cache():
    profile = minimax_h3_disaggregated_profile()
    svc0 = SimpleNamespace(endpoint=SimpleNamespace(identity=Identity("i0", "l", "s0", 0, "a0")))
    svc1 = SimpleNamespace(endpoint=SimpleNamespace(identity=Identity("i1", "l", "s1", 0, "a0")))
    conn = VersionedStageConnector(
        "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
    )
    pipe_id = Identity("pipe-kv", "lease-kv", "pipeline", 0, "act-0")

    # Default StageResetState(0, "ar_encoder") has has_kv_cache=False, conflicting with stage 0.
    default_encoder_p0 = StageParticipant(
        0,
        "ar_encoder",
        0,
        svc0,
        lambda: ResidencyWitness(0, "ar_encoder", 0, 6000, "ar-1", "wt-0"),
        StageResetState(0, "ar_encoder"),
    )
    valid_dit_p1 = StageParticipant(
        1,
        "dit_diffusion",
        0,
        svc1,
        lambda: ResidencyWitness(1, "dit_diffusion", 0, 6001, "dit-1", "wt-1"),
        StageResetState(1, "dit_diffusion", has_kv_cache=False),
    )
    with pytest.raises(BoxError) as enc_exc:
        MultiStageCoordinator(profile, [default_encoder_p0, valid_dit_p1], [conn], pipe_id)
    assert enc_exc.value.code == "restart_required"
    assert "has_kv_cache" in str(enc_exc.value)

    # Stage 1 declares has_kv_cache=False, so setting has_kv_cache=True is also rejected.
    valid_encoder_state = StageResetState(
        0,
        "ar_encoder",
        has_kv_cache=True,
        kv_cache={"req-1": "kv-a", "req-2": "kv-b"},
    )
    valid_encoder_p0 = StageParticipant(
        0,
        "ar_encoder",
        0,
        svc0,
        lambda: ResidencyWitness(0, "ar_encoder", 0, 6000, "ar-1", "wt-0"),
        valid_encoder_state,
    )
    mismatched_dit_p1 = StageParticipant(
        1,
        "dit_diffusion",
        0,
        svc1,
        lambda: ResidencyWitness(1, "dit_diffusion", 0, 6001, "dit-1", "wt-1"),
        StageResetState(1, "dit_diffusion", has_kv_cache=True),
    )
    with pytest.raises(BoxError) as dit_exc:
        MultiStageCoordinator(profile, [valid_encoder_p0, mismatched_dit_p1], [conn], pipe_id)
    assert dit_exc.value.code == "restart_required"
    assert "has_kv_cache" in str(dit_exc.value)

    # Reset state whose (stage_id, model_role) disagrees with the participant is also rejected.
    wrong_addr_p0 = StageParticipant(
        0,
        "ar_encoder",
        0,
        svc0,
        lambda: ResidencyWitness(0, "ar_encoder", 0, 6000, "ar-1", "wt-0"),
        StageResetState(1, "dit_diffusion", has_kv_cache=True),
    )
    with pytest.raises(BoxError) as addr_exc:
        MultiStageCoordinator(profile, [wrong_addr_p0, valid_dit_p1], [conn], pipe_id)
    assert addr_exc.value.code == "restart_required"
    assert "address" in str(addr_exc.value)

    # Aligned encoder state enrolls cleanly and clears populated kv_cache on reset.
    coord = MultiStageCoordinator(profile, [valid_encoder_p0, valid_dit_p1], [conn], pipe_id)
    coord.boot()
    res = coord.execute_reset(
        Command("reset_state", "tx-kv-rst", "tx-kv-rst", monotonic() + 30.0, coord.identity, {})
    )
    assert res["code"] == "ok"
    assert valid_encoder_state.kv_cache == {}
    assert res["details"]["reset"]["stages"][0]["cleared_kv_entries"] == 2
    assert res["details"]["reset"]["stages"][1]["cleared_kv_entries"] == 0


def test_multistage_simultaneous_compound_activation_provenance_and_uninstall(
    tmp_path, monkeypatch
):
    """PR-2 Sub-stage 4: simultaneous multi-stage activation with #1133 manifest provenance."""
    from inferrsi.box.protocol import (
        PatchHistory,
        encode,
        runtime_manifest_digest,
        validate_receipt,
    )

    pkg = "omni_multistage_sub4_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    ar_mod = importlib.import_module(f"{pkg}.ar")
    dit_mod = importlib.import_module(f"{pkg}.dit")

    try:
        profile = minimax_h3_disaggregated_profile(encoder_ranks=1, dit_ranks=1)
        svc0 = _make_service(0, pkg, rank=0)
        svc1 = _make_service(1, pkg, rank=0)
        state0 = StageResetState(
            0,
            "ar_encoder",
            has_kv_cache=True,
            stage_buffers={"tokens": [1]},
            kv_cache={"req-0": "kv-0"},
        )
        state1 = StageResetState(
            1, "dit_diffusion", has_kv_cache=False, stage_buffers={"latents": [2]}
        )
        participants = [
            StageParticipant(
                0,
                "ar_encoder",
                0,
                svc0,
                lambda: ResidencyWitness(0, "ar_encoder", 0, 7000, "ar-0", "wt-ar-0"),
                state0,
            ),
            StageParticipant(
                1,
                "dit_diffusion",
                0,
                svc1,
                lambda: ResidencyWitness(1, "dit_diffusion", 0, 7001, "dit-0", "wt-dit-0"),
                state1,
            ),
        ]
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        ar_key = module_key("worker", f"{pkg}.ar", stage_id=0, model_role="ar_encoder")
        dit_key = module_key("worker", f"{pkg}.dit", stage_id=1, model_role="dit_diffusion")
        baseline_manifest = {
            ar_key: source_hash(base_ar),
            dit_key: source_hash(base_dit),
        }
        pipe_id = Identity("pipe-sub4", "lease-sub4", "pipeline", 0, "act-0")

        # Invalid baseline_modules configuration fails closed at construction.
        with pytest.raises(BoxError) as no_comp_exc:
            MultiStageCoordinator(
                profile,
                participants,
                [conn],
                pipe_id,
                allow_compound=False,
                baseline_modules=baseline_manifest,
            )
        assert no_comp_exc.value.code == "invalid_request"

        with pytest.raises(BoxError) as missing_manifest_exc:
            MultiStageCoordinator(
                profile,
                participants,
                [conn],
                pipe_id,
                allow_compound=True,
                baseline_modules=None,
            )
        assert missing_manifest_exc.value.code == "invalid_request"
        assert "baseline_modules" in str(missing_manifest_exc.value)

        with pytest.raises(BoxError) as empty_manifest_exc:
            MultiStageCoordinator(
                profile,
                participants,
                [conn],
                pipe_id,
                allow_compound=True,
                baseline_modules={},
            )
        assert empty_manifest_exc.value.code == "invalid_request"
        assert svc0.prepared is None and svc1.prepared is None

        coord = MultiStageCoordinator(
            profile,
            participants,
            [conn],
            pipe_id,
            allow_compound=True,
            baseline_modules=baseline_manifest,
        )
        boot = coord.boot()
        expected_base_artifact = "sha256:" + runtime_manifest_digest(baseline_manifest)
        assert boot["artifact_id"] == expected_base_artifact
        assert coord.artifact_id == expected_base_artifact

        # Mixed provenance revisions across stages fail closed before drain.
        bad_rev_patch = CompoundPatchSpec(
            patch_id="p-bad-rev",
            edits=(
                PatchSpec(
                    patch_id="p-bad-rev",
                    module=f"{pkg}.ar",
                    instance_id="pipe-sub4",
                    generation=0,
                    base_hash=source_hash(base_ar),
                    targets=("encode_step",),
                    source=base_ar.replace("+ 1", "+ 10"),
                    baseline_revision="rev-base",
                    candidate_revision="rev-a",
                    stage_id=0,
                    model_role="ar_encoder",
                ),
                PatchSpec(
                    patch_id="p-bad-rev",
                    module=f"{pkg}.dit",
                    instance_id="pipe-sub4",
                    generation=0,
                    base_hash=source_hash(base_dit),
                    targets=("denoise_step",),
                    source=base_dit.replace("* 2", "* 3"),
                    baseline_revision="rev-base",
                    candidate_revision="rev-b",
                    stage_id=1,
                    model_role="dit_diffusion",
                ),
            ),
        )
        bad_rev_res = coord.execute_install(
            Command(
                "install",
                "tx-bad-rev",
                "tx-bad-rev",
                monotonic() + 30.0,
                coord.identity,
                bad_rev_patch.payload(),
            )
        )
        assert bad_rev_res["code"] == "invalid_request"
        assert coord.pipeline_generation == 0

        # Base hash mismatch against the active runtime manifest fails closed with base_mismatch.
        bad_base_patch = CompoundPatchSpec(
            patch_id="p-bad-base",
            edits=(
                PatchSpec(
                    patch_id="p-bad-base",
                    module=f"{pkg}.ar",
                    instance_id="pipe-sub4",
                    generation=0,
                    base_hash="0" * 64,
                    targets=("encode_step",),
                    source=base_ar.replace("+ 1", "+ 10"),
                    baseline_revision="rev-base",
                    candidate_revision="rev-cand-1",
                    stage_id=0,
                    model_role="ar_encoder",
                ),
                PatchSpec(
                    patch_id="p-bad-base",
                    module=f"{pkg}.dit",
                    instance_id="pipe-sub4",
                    generation=0,
                    base_hash=source_hash(base_dit),
                    targets=("denoise_step",),
                    source=base_dit.replace("* 2", "* 3"),
                    baseline_revision="rev-base",
                    candidate_revision="rev-cand-1",
                    stage_id=1,
                    model_role="dit_diffusion",
                ),
            ),
        )
        bad_base_res = coord.execute_install(
            Command(
                "install",
                "tx-bad-base",
                "tx-bad-base",
                monotonic() + 30.0,
                coord.identity,
                bad_base_patch.payload(),
            )
        )
        assert bad_base_res["code"] == "base_mismatch"
        assert coord.pipeline_generation == 0

        # Valid simultaneous activation of stage 0 (1 rank) + stage 1 (2 ranks) in one transaction.
        cand_ar = base_ar.replace("+ 1", "+ 10")
        cand_dit = base_dit.replace("* 2", "* 5")
        delayed_chunk = conn.send({"hidden": "gen0-pre-sub4"})
        sub4_patch = CompoundPatchSpec(
            patch_id="p-sub4",
            edits=(
                PatchSpec(
                    patch_id="p-sub4",
                    module=f"{pkg}.ar",
                    instance_id="pipe-sub4",
                    generation=0,
                    base_hash=source_hash(base_ar),
                    targets=("encode_step",),
                    source=cand_ar,
                    baseline_revision="rev-base",
                    candidate_revision="rev-cand-1",
                    stage_id=0,
                    model_role="ar_encoder",
                ),
                PatchSpec(
                    patch_id="p-sub4",
                    module=f"{pkg}.dit",
                    instance_id="pipe-sub4",
                    generation=0,
                    base_hash=source_hash(base_dit),
                    targets=("denoise_step",),
                    source=cand_dit,
                    baseline_revision="rev-base",
                    candidate_revision="rev-cand-1",
                    stage_id=1,
                    model_role="dit_diffusion",
                ),
            ),
        )
        cmd_sub4 = Command(
            "install",
            "tx-sub4",
            "tx-sub4",
            monotonic() + 30.0,
            coord.identity,
            sub4_patch.payload(),
        )
        res_sub4 = coord.execute_install(cmd_sub4)
        assert res_sub4["code"] == "ok"
        assert res_sub4["phase"] == "committed"
        assert coord.pipeline_generation == 1
        assert ar_mod.encode_step(3) == 13
        assert dit_mod.denoise_step(3) == 15
        assert state0.kv_cache == {} and state0.stage_buffers == {}
        assert state1.stage_buffers == {}
        assert res_sub4["details"]["stages"] == [[0, "ar_encoder"], [1, "dit_diffusion"]]
        expected_cand_manifest = {
            ar_key: source_hash(cand_ar),
            dit_key: source_hash(cand_dit),
        }
        expected_cand_artifact = "sha256:" + runtime_manifest_digest(expected_cand_manifest)
        assert res_sub4["details"]["artifact_id"] == expected_cand_artifact
        assert res_sub4["details"]["manifest_modules"] == expected_cand_manifest
        assert res_sub4["details"]["candidate_revision"] == "rev-cand-1"
        assert coord.artifact_id == expected_cand_artifact
        validated, _ = validate_receipt(
            cmd_sub4, encode(res_sub4), {}, {}, coord.reset_items
        )

        known_after = {
            k: (validated["details"]["source_hashes"][k], validated["details"]["bindings"][k])
            for k in validated["details"]["bindings"]
        }
        patches_state = {
            "p-sub4": PatchHistory(
                previous={
                    ar_key: (source_hash(base_ar), None),
                    dit_key: (source_hash(base_dit), None),
                },
                targets={
                    ar_key: ("encode_step",),
                    dit_key: ("denoise_step",),
                },
            )
        }

        # reset_state verifies active compound manifest stays intact and advances generation.
        cmd_rst = Command(
            "reset_state", "tx-sub4-rst", "tx-sub4-rst", monotonic() + 30.0, coord.identity, {}
        )
        res_rst = coord.execute_reset(cmd_rst)
        assert res_rst["code"] == "ok"
        assert res_rst["details"]["artifact_id"] == expected_cand_artifact
        validate_receipt(
            cmd_rst, encode(res_rst), patches_state, known_after, coord.reset_items
        )

        # Atomic multi-stage uninstall unwinds both stage 0 and both ranks of stage 1 together.
        cmd_un = Command(
            "uninstall",
            "tx-sub4-un",
            "tx-sub4-un",
            monotonic() + 30.0,
            coord.identity,
            {"patch_id": "p-sub4"},
        )
        res_un = coord.execute_uninstall(cmd_un)
        assert res_un["code"] == "ok"
        assert res_un["phase"] == "committed"
        assert ar_mod.encode_step(3) == 4
        assert dit_mod.denoise_step(3) == 6
        assert res_un["details"]["artifact_id"] == expected_base_artifact
        assert res_un["details"]["manifest_modules"] == baseline_manifest
        assert coord.artifact_id == expected_base_artifact
        validate_receipt(
            cmd_un, encode(res_un), patches_state, known_after, coord.reset_items
        )

        # Pre-activation delayed gen-0 chunk still fails closed and isolates pipeline.
        with pytest.raises(BoxError) as stale_exc:
            coord.deliver_connector_chunk("shm_stage0_to_stage1", delayed_chunk)
        assert stale_exc.value.code == "in_doubt"
        assert coord.isolated is True
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_simultaneous_partial_commit_rolls_back_across_stages(tmp_path, monkeypatch):
    """When stage 1 fails commit after stage 0 commits, stage 0 rolls back and manifest stays."""
    from inferrsi.box.protocol import encode, runtime_manifest_digest, validate_receipt

    pkg = "omni_multistage_sub4_rb_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    ar_mod = importlib.import_module(f"{pkg}.ar")
    dit_mod = importlib.import_module(f"{pkg}.dit")

    try:
        profile = minimax_h3_disaggregated_profile(encoder_ranks=1, dit_ranks=1)
        svc0 = _make_service(0, pkg, rank=0)
        svc1 = _make_service(1, pkg, rank=0)
        participants = [
            StageParticipant(
                0,
                "ar_encoder",
                0,
                svc0,
                lambda: ResidencyWitness(0, "ar_encoder", 0, 8000, "ar-0", "wt-ar-0"),
                StageResetState(0, "ar_encoder", has_kv_cache=True),
            ),
            StageParticipant(
                1,
                "dit_diffusion",
                0,
                svc1,
                lambda: ResidencyWitness(1, "dit_diffusion", 0, 8001, "dit-0", "wt-dit-0"),
                StageResetState(1, "dit_diffusion", has_kv_cache=False),
            ),
        ]
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        ar_key = module_key("worker", f"{pkg}.ar", stage_id=0, model_role="ar_encoder")
        dit_key = module_key("worker", f"{pkg}.dit", stage_id=1, model_role="dit_diffusion")
        baseline_manifest = {ar_key: source_hash(base_ar), dit_key: source_hash(base_dit)}
        expected_base_artifact = "sha256:" + runtime_manifest_digest(baseline_manifest)

        coord = MultiStageCoordinator(
            profile,
            participants,
            [conn],
            Identity("pipe-sub4-rb", "lease-sub4-rb", "pipeline", 0, "act-0"),
            allow_compound=True,
            baseline_modules=baseline_manifest,
        )
        coord.boot()

        # Inject commit failure on stage 1 rank 0 after stage 0 rank 0 commits.
        def _fail_commit(_cmd):
            raise RuntimeError("stage1 rank0 commit boom")

        svc1.group_commit = _fail_commit
        patch = CompoundPatchSpec(
            patch_id="p-sub4-rb",
            edits=(
                PatchSpec(
                    patch_id="p-sub4-rb",
                    module=f"{pkg}.ar",
                    instance_id="pipe-sub4-rb",
                    generation=0,
                    base_hash=source_hash(base_ar),
                    targets=("encode_step",),
                    source=base_ar.replace("+ 1", "+ 42"),
                    baseline_revision="rev-base",
                    candidate_revision="rev-cand",
                    stage_id=0,
                    model_role="ar_encoder",
                ),
                PatchSpec(
                    patch_id="p-sub4-rb",
                    module=f"{pkg}.dit",
                    instance_id="pipe-sub4-rb",
                    generation=0,
                    base_hash=source_hash(base_dit),
                    targets=("denoise_step",),
                    source=base_dit.replace("* 2", "* 9"),
                    baseline_revision="rev-base",
                    candidate_revision="rev-cand",
                    stage_id=1,
                    model_role="dit_diffusion",
                ),
            ),
        )
        cmd = Command(
            "install",
            "tx-sub4-rb",
            "tx-sub4-rb",
            monotonic() + 30.0,
            coord.identity,
            patch.payload(),
        )
        res = coord.execute_install(cmd)
        assert res["code"] == "rolled_back"
        assert res["phase"] == "rolled_back"
        assert res["details"]["failed_stage"] == [1, "dit_diffusion", 0]
        assert res["details"]["artifact_id"] == expected_base_artifact
        assert coord.isolated is False
        assert coord.pipeline_generation == 1
        assert ar_mod.encode_step(3) == 4
        assert dit_mod.denoise_step(3) == 6
        assert svc0.prepared is None and svc1.prepared is None
        validate_receipt(cmd, encode(res), {}, {}, coord.reset_items)
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_reset_detects_mutated_kv_flag_and_follower_rank_drift(tmp_path, monkeypatch):
    """Runtime drift on StageResetState.has_kv_cache or follower rank source fails closed."""
    pkg = "omni_multistage_drift_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)

    try:
        profile = minimax_h3_disaggregated_profile()
        svc0 = _make_service(0, pkg)
        svc1 = _make_service(1, pkg)
        state0 = StageResetState(0, "ar_encoder", has_kv_cache=True, kv_cache={"k": "v"})
        p0 = StageParticipant(
            0,
            "ar_encoder",
            0,
            svc0,
            lambda: ResidencyWitness(0, "ar_encoder", 0, 9000, "ar-0", "wt-0"),
            state0,
        )
        p1 = StageParticipant(
            1,
            "dit_diffusion",
            0,
            svc1,
            lambda: ResidencyWitness(1, "dit_diffusion", 0, 9001, "dit-0", "wt-1"),
            StageResetState(1, "dit_diffusion", has_kv_cache=False),
        )
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        coord = MultiStageCoordinator(
            profile, [p0, p1], [conn], Identity("pipe-dr", "lease-dr", "pipeline", 0, "act-0")
        )
        coord.boot()

        # Post-enrollment mutation of has_kv_cache must fail closed with in_doubt on reset.
        state0.has_kv_cache = False
        res = coord.execute_reset(
            Command("reset_state", "tx-dr", "tx-dr", monotonic() + 30.0, coord.identity, {})
        )
        assert res["code"] == "in_doubt"
        assert coord.isolated is True
    finally:
        for name in (pkg, f"{pkg}.ar"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_compound_create_and_uninstall_restores_manifest(tmp_path, monkeypatch):
    """Compound install creating a helper module on stage 0 + editing stage 1 uninstalls cleanly."""
    from inferrsi.box.protocol import runtime_manifest_digest

    pkg = "omni_multistage_sub4_create_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    importlib.import_module(f"{pkg}.ar")
    dit_mod = importlib.import_module(f"{pkg}.dit")

    try:
        profile = minimax_h3_disaggregated_profile(encoder_ranks=1, dit_ranks=1)
        svc0 = _make_service(0, pkg, rank=0)
        svc1 = _make_service(1, pkg, rank=0)
        participants = [
            StageParticipant(
                0,
                "ar_encoder",
                0,
                svc0,
                lambda: ResidencyWitness(0, "ar_encoder", 0, 9100, "ar-0", "wt-ar-0"),
                StageResetState(0, "ar_encoder", has_kv_cache=True),
            ),
            StageParticipant(
                1,
                "dit_diffusion",
                0,
                svc1,
                lambda: ResidencyWitness(1, "dit_diffusion", 0, 9101, "dit-0", "wt-dit-0"),
                StageResetState(1, "dit_diffusion", has_kv_cache=False),
            ),
        ]
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        ar_key = module_key("worker", f"{pkg}.ar", stage_id=0, model_role="ar_encoder")
        dit_key = module_key("worker", f"{pkg}.dit", stage_id=1, model_role="dit_diffusion")
        helper_name = f"{pkg}.helper"
        helper_key = module_key("worker", helper_name, stage_id=0, model_role="ar_encoder")
        baseline_manifest = {ar_key: source_hash(base_ar), dit_key: source_hash(base_dit)}
        expected_base_artifact = "sha256:" + runtime_manifest_digest(baseline_manifest)

        coord = MultiStageCoordinator(
            profile,
            participants,
            [conn],
            Identity("pipe-create", "lease-create", "pipeline", 0, "act-0"),
            allow_compound=True,
            baseline_modules=baseline_manifest,
        )
        coord.boot()

        helper_src = "def offset(x):\n    return x + 7\n"
        cand_dit = base_dit.replace("* 2", "* 5")
        patch = CompoundPatchSpec(
            patch_id="p-create-sub4",
            edits=(
                PatchSpec(
                    patch_id="p-create-sub4",
                    module=helper_name,
                    instance_id="pipe-create",
                    generation=0,
                    base_hash=None,
                    targets=(),
                    source=helper_src,
                    baseline_revision="rev-base",
                    candidate_revision="rev-create",
                    action="create",
                    stage_id=0,
                    model_role="ar_encoder",
                ),
                PatchSpec(
                    patch_id="p-create-sub4",
                    module=f"{pkg}.dit",
                    instance_id="pipe-create",
                    generation=0,
                    base_hash=source_hash(base_dit),
                    targets=("denoise_step",),
                    source=cand_dit,
                    baseline_revision="rev-base",
                    candidate_revision="rev-create",
                    stage_id=1,
                    model_role="dit_diffusion",
                ),
            ),
        )
        res_in = coord.execute_install(
            Command(
                "install",
                "tx-create-in",
                "tx-create-in",
                monotonic() + 30.0,
                coord.identity,
                patch.payload(),
            )
        )
        assert res_in["code"] == "ok"
        assert res_in["phase"] == "committed"
        expected_cand_manifest = {
            ar_key: source_hash(base_ar),
            dit_key: source_hash(cand_dit),
            helper_key: source_hash(helper_src),
        }
        expected_cand_artifact = "sha256:" + runtime_manifest_digest(expected_cand_manifest)
        assert res_in["details"]["artifact_id"] == expected_cand_artifact
        assert res_in["details"]["manifest_modules"] == expected_cand_manifest
        assert dit_mod.denoise_step(3) == 15

        res_un = coord.execute_uninstall(
            Command(
                "uninstall",
                "tx-create-un",
                "tx-create-un",
                monotonic() + 30.0,
                coord.identity,
                {"patch_id": "p-create-sub4"},
            )
        )
        assert res_un["code"] == "ok"
        assert res_un["phase"] == "committed"
        assert coord.isolated is False
        assert res_un["details"]["artifact_id"] == expected_base_artifact
        assert res_un["details"]["manifest_modules"] == baseline_manifest
        assert coord.artifact_id == expected_base_artifact
        assert helper_key not in res_un["details"]["source_hashes"]
        assert helper_name not in svc0.endpoint.log.modules
        assert dit_mod.denoise_step(3) == 6
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit", f"{pkg}.helper"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_partial_commit_with_created_module_rolls_back_cleanly(tmp_path, monkeypatch):
    """Stage 0 creates a helper and commits; stage 1 then fails commit.

    Reversal drops the created module from the worker log, so post-rollback verification
    must prove the pre-install manifest without re-inspecting it and must prove the created
    module absent on every affected rank instead of isolating the restored pipeline.
    """
    from inferrsi.box.protocol import encode, runtime_manifest_digest, validate_receipt

    pkg = "omni_multistage_create_rb_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    importlib.import_module(f"{pkg}.ar")
    dit_mod = importlib.import_module(f"{pkg}.dit")

    try:
        profile = minimax_h3_disaggregated_profile(encoder_ranks=1, dit_ranks=1)
        svc0 = _make_service(0, pkg, rank=0)
        svc1 = _make_service(1, pkg, rank=0)
        participants = [
            StageParticipant(
                0,
                "ar_encoder",
                0,
                svc0,
                lambda: ResidencyWitness(0, "ar_encoder", 0, 9200, "ar-0", "wt-ar-0"),
                StageResetState(0, "ar_encoder", has_kv_cache=True),
            ),
            StageParticipant(
                1,
                "dit_diffusion",
                0,
                svc1,
                lambda: ResidencyWitness(1, "dit_diffusion", 0, 9201, "dit-0", "wt-dit-0"),
                StageResetState(1, "dit_diffusion", has_kv_cache=False),
            ),
        ]
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        ar_key = module_key("worker", f"{pkg}.ar", stage_id=0, model_role="ar_encoder")
        dit_key = module_key("worker", f"{pkg}.dit", stage_id=1, model_role="dit_diffusion")
        helper_name = f"{pkg}.helper"
        helper_key = module_key("worker", helper_name, stage_id=0, model_role="ar_encoder")
        baseline_manifest = {ar_key: source_hash(base_ar), dit_key: source_hash(base_dit)}
        expected_base_artifact = "sha256:" + runtime_manifest_digest(baseline_manifest)

        coord = MultiStageCoordinator(
            profile,
            participants,
            [conn],
            Identity("pipe-create-rb", "lease-create-rb", "pipeline", 0, "act-0"),
            allow_compound=True,
            baseline_modules=baseline_manifest,
        )
        coord.boot()

        # Stage 1 fails commit after stage 0 already committed the created helper.
        def _fail_commit(_cmd):
            raise RuntimeError("stage1 rank0 commit boom")

        svc1.group_commit = _fail_commit
        helper_src = "def offset(x):\n    return x + 7\n"
        patch = CompoundPatchSpec(
            patch_id="p-create-rb",
            edits=(
                PatchSpec(
                    patch_id="p-create-rb",
                    module=helper_name,
                    instance_id="pipe-create-rb",
                    generation=0,
                    base_hash=None,
                    targets=(),
                    source=helper_src,
                    baseline_revision="rev-base",
                    candidate_revision="rev-create-rb",
                    action="create",
                    stage_id=0,
                    model_role="ar_encoder",
                ),
                PatchSpec(
                    patch_id="p-create-rb",
                    module=f"{pkg}.dit",
                    instance_id="pipe-create-rb",
                    generation=0,
                    base_hash=source_hash(base_dit),
                    targets=("denoise_step",),
                    source=base_dit.replace("* 2", "* 5"),
                    baseline_revision="rev-base",
                    candidate_revision="rev-create-rb",
                    stage_id=1,
                    model_role="dit_diffusion",
                ),
            ),
        )
        cmd = Command(
            "install",
            "tx-create-rb",
            "tx-create-rb",
            monotonic() + 30.0,
            coord.identity,
            patch.payload(),
        )
        res = coord.execute_install(cmd)
        assert res["code"] == "rolled_back"
        assert res["phase"] == "rolled_back"
        assert coord.isolated is False
        assert res["details"]["failed_stage"] == [1, "dit_diffusion", 0]
        assert res["details"]["artifact_id"] == expected_base_artifact
        assert res["details"]["manifest_modules"] == baseline_manifest
        assert coord.artifact_id == expected_base_artifact
        # The created module is gone from every rank log and from the loaded module set.
        assert helper_key not in res["details"]["source_hashes"]
        assert helper_name not in svc0.endpoint.log.modules
        assert helper_name not in svc1.endpoint.log.modules
        assert helper_name not in sys.modules
        assert dit_mod.denoise_step(3) == 6
        assert svc0.prepared is None and svc1.prepared is None
        validate_receipt(cmd, encode(res), {}, {}, coord.reset_items)
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit", f"{pkg}.helper"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_uninstall_withholds_receipt_when_follower_retains_removed_module(
    tmp_path, monkeypatch
):
    """A follower rank that still lists a removed module must withhold the uninstall receipt.

    Both rank logs hold the correct restored baseline manifest, so the lead-keyed proofs
    cannot see the follower; absence is re-checked per rank before reporting the artifact.

    A second in-process rank cannot run a real ``create`` commit for the same module name
    (the module slot is process-global), so the follower rank's transaction calls are
    replaced by a log-level stand-in that keeps the removed module registered.
    """
    from inferrsi.box.protocol import encode, receipt

    pkg = "omni_multistage_follower_retain_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    importlib.import_module(f"{pkg}.ar")
    importlib.import_module(f"{pkg}.dit")

    try:
        profile = minimax_h3_disaggregated_profile(encoder_ranks=2, dit_ranks=1)
        svc0_r0 = _make_service(0, pkg, rank=0)
        svc0_r1 = _make_service(0, pkg, rank=1)
        svc1 = _make_service(1, pkg, rank=0)
        participants = [
            StageParticipant(
                0,
                "ar_encoder",
                0,
                svc0_r0,
                lambda: ResidencyWitness(0, "ar_encoder", 0, 9300, "ar-0", "wt-ar-0"),
                StageResetState(0, "ar_encoder", has_kv_cache=True),
            ),
            StageParticipant(
                0,
                "ar_encoder",
                1,
                svc0_r1,
                lambda: ResidencyWitness(0, "ar_encoder", 1, 9301, "ar-1", "wt-ar-1"),
                StageResetState(0, "ar_encoder", has_kv_cache=True),
            ),
            StageParticipant(
                1,
                "dit_diffusion",
                0,
                svc1,
                lambda: ResidencyWitness(1, "dit_diffusion", 0, 9302, "dit-0", "wt-dit-0"),
                StageResetState(1, "dit_diffusion", has_kv_cache=False),
            ),
        ]
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        ar_key = module_key("worker", f"{pkg}.ar", stage_id=0, model_role="ar_encoder")
        dit_key = module_key("worker", f"{pkg}.dit", stage_id=1, model_role="dit_diffusion")
        helper_name = f"{pkg}.helper"
        baseline_manifest = {ar_key: source_hash(base_ar), dit_key: source_hash(base_dit)}

        coord = MultiStageCoordinator(
            profile,
            participants,
            [conn],
            Identity("pipe-retain", "lease-retain", "pipeline", 0, "act-0"),
            allow_compound=True,
            baseline_modules=baseline_manifest,
        )
        coord.boot()

        # Follower rank stand-in: it registers the created module during install and never
        # drops it, which is exactly the divergent-follower state the absence check must catch.
        def _follower_prepare(cmd):
            return {"authorized": cmd.transaction_id}

        def _follower_commit(cmd):
            if cmd.operation == "install":
                svc0_r1.endpoint.log.modules[helper_name] = svc0_r0.endpoint.log.modules[
                    helper_name
                ]
            svc0_r1.endpoint.identity = Identity(
                cmd.expected.instance_id,
                cmd.expected.lease_id,
                cmd.expected.participant,
                cmd.expected.generation + 1,
                f"act-{cmd.operation_id}",
            )
            return encode(
                receipt(
                    cmd,
                    svc0_r1.endpoint.identity,
                    "ok",
                    phase="committed",
                    details={"stage_id": 0},
                )
            )

        svc0_r1.prepare = _follower_prepare
        svc0_r1.group_commit = _follower_commit

        helper_src = "def offset(x):\n    return x + 7\n"
        patch = CompoundPatchSpec(
            patch_id="p-retain",
            edits=(
                PatchSpec(
                    patch_id="p-retain",
                    module=helper_name,
                    instance_id="pipe-retain",
                    generation=0,
                    base_hash=None,
                    targets=(),
                    source=helper_src,
                    baseline_revision="rev-base",
                    candidate_revision="rev-retain",
                    action="create",
                    stage_id=0,
                    model_role="ar_encoder",
                ),
                PatchSpec(
                    patch_id="p-retain",
                    module=f"{pkg}.dit",
                    instance_id="pipe-retain",
                    generation=0,
                    base_hash=source_hash(base_dit),
                    targets=("denoise_step",),
                    source=base_dit.replace("* 2", "* 5"),
                    baseline_revision="rev-base",
                    candidate_revision="rev-retain",
                    stage_id=1,
                    model_role="dit_diffusion",
                ),
            ),
        )
        res_in = coord.execute_install(
            Command(
                "install",
                "tx-retain-in",
                "tx-retain-in",
                monotonic() + 30.0,
                coord.identity,
                patch.payload(),
            )
        )
        assert res_in["code"] == "ok"
        assert res_in["phase"] == "committed"
        assert helper_name in svc0_r0.endpoint.log.modules
        assert helper_name in svc0_r1.endpoint.log.modules

        res_un = coord.execute_uninstall(
            Command(
                "uninstall",
                "tx-retain-un",
                "tx-retain-un",
                monotonic() + 30.0,
                coord.identity,
                {"patch_id": "p-retain"},
            )
        )
        # The lead-keyed proofs still show a clean restored manifest, so only the per-rank
        # absence check can withhold the receipt.
        assert res_un["code"] == "in_doubt"
        assert res_un["phase"] == "in_doubt"
        assert coord.isolated is True
        assert helper_name in res_un["details"]["reason"]
        assert "still lists module" in res_un["details"]["reason"]
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit", f"{pkg}.helper"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_install_module_maps_share_one_role_expansion():
    """The proof map and the created-module map must come from one role expansion.

    ``_rollback_committed`` strips the created entries out of ``extra_modules`` by exact
    tuple equality, so a second expansion in either place would silently re-inspect a
    created module after reversal and isolate the restored pipeline.
    """
    from inferrsi.box.repos.vllm_omni.multistage import (
        edit_role_modules,
        expanded_roles,
        install_module_maps,
    )

    assert expanded_roles("worker") == ("worker",)
    assert expanded_roles("core") == ("core",)
    assert expanded_roles("all") == ("worker", "core")

    def _edit(module: str, role: str, action: str = "edit") -> PatchSpec:
        return PatchSpec(
            patch_id="p-maps",
            module=module,
            instance_id="pipe-maps",
            generation=0,
            base_hash=None if action == "create" else "0" * 64,
            targets=() if action == "create" else ("step",),
            source="def step(x):\n    return x\n",
            baseline_revision="rev-base",
            candidate_revision="rev-cand",
            role=role,
            action=action,
            stage_id=0,
            model_role="ar_encoder",
        )

    for role in ("worker", "core", "all"):
        created_edit = _edit("pkg.helper", role, action="create")
        edited = _edit("pkg.ar", role)
        routed = {(0, "ar_encoder"): [created_edit, edited]}
        extra_modules, created_modules = install_module_maps(routed)

        assert extra_modules == {(0, "ar_encoder"): edit_role_modules([created_edit, edited])}
        assert created_modules == {(0, "ar_encoder"): edit_role_modules([created_edit])}

        # The rollback strip is plain tuple equality against created_modules.
        stripped = [
            item
            for item in extra_modules[(0, "ar_encoder")]
            if item not in set(created_modules[(0, "ar_encoder")])
        ]
        assert stripped == edit_role_modules([edited])
        assert not [item for item in stripped if item[1] == "pkg.helper"]

    # A stage without a create edit keeps its proof map and gains no created entry.
    extra_modules, created_modules = install_module_maps(
        {(1, "dit_diffusion"): [_edit("pkg.dit", "worker")]}
    )
    assert extra_modules == {(1, "dit_diffusion"): [("worker", "pkg.dit")]}
    assert created_modules == {}


def test_multistage_compound_core_and_all_roles_never_reach_the_manifest(tmp_path, monkeypatch):
    """role='core'/'all' edits must never write a runtime-manifest key the parser rejects.

    A stage process only exposes role='worker' modules, so the manifest stays worker-only:
    a core/all key could never be satisfied by proof collection and would break every later
    proof collection and the uninstall removed-module loop. Such edits are refused before
    drain, and the manifest, proof collection and uninstall stay healthy afterwards.
    """
    from inferrsi.box.protocol import runtime_manifest_digest

    pkg = "omni_multistage_role_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    ar_mod = importlib.import_module(f"{pkg}.ar")
    dit_mod = importlib.import_module(f"{pkg}.dit")

    try:
        profile = minimax_h3_disaggregated_profile(encoder_ranks=1, dit_ranks=1)
        svc0 = _make_service(0, pkg, rank=0)
        svc1 = _make_service(1, pkg, rank=0)
        participants = [
            StageParticipant(
                0,
                "ar_encoder",
                0,
                svc0,
                lambda: ResidencyWitness(0, "ar_encoder", 0, 9400, "ar-0", "wt-ar-0"),
                StageResetState(0, "ar_encoder", has_kv_cache=True),
            ),
            StageParticipant(
                1,
                "dit_diffusion",
                0,
                svc1,
                lambda: ResidencyWitness(1, "dit_diffusion", 0, 9401, "dit-0", "wt-dit-0"),
                StageResetState(1, "dit_diffusion", has_kv_cache=False),
            ),
        ]
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        ar_key = module_key("worker", f"{pkg}.ar", stage_id=0, model_role="ar_encoder")
        dit_key = module_key("worker", f"{pkg}.dit", stage_id=1, model_role="dit_diffusion")
        helper_name = f"{pkg}.helper"
        baseline_manifest = {ar_key: source_hash(base_ar), dit_key: source_hash(base_dit)}
        expected_base_artifact = "sha256:" + runtime_manifest_digest(baseline_manifest)
        pipe_id = Identity("pipe-role", "lease-role", "pipeline", 0, "act-0")

        # The parser side is the contract: a baseline manifest may not claim a non-worker role.
        for bad_role in ("core", "all"):
            bad_key = module_key(bad_role, f"{pkg}.ar", stage_id=0, model_role="ar_encoder")
            bad_baseline = {bad_key: source_hash(base_ar), dit_key: source_hash(base_dit)}
            with pytest.raises(BoxError) as bad_base_exc:
                MultiStageCoordinator(
                    profile,
                    participants,
                    [conn],
                    pipe_id,
                    allow_compound=True,
                    baseline_modules=bad_baseline,
                )
            assert bad_base_exc.value.code == "invalid_request"
            assert "role='worker'" in str(bad_base_exc.value)

        coord = MultiStageCoordinator(
            profile,
            participants,
            [conn],
            pipe_id,
            allow_compound=True,
            baseline_modules=baseline_manifest,
        )
        boot = coord.boot()
        assert boot["artifact_id"] == expected_base_artifact

        # The write side goes through the same parser, so no future routing relaxation can
        # smuggle a non-worker key into the manifest.
        for bad_role in ("core", "all"):
            with pytest.raises(BoxError) as key_exc:
                coord._manifest_key_for(
                    PatchSpec(
                        patch_id="p-role",
                        module=f"{pkg}.ar",
                        instance_id="pipe-role",
                        generation=0,
                        base_hash=source_hash(base_ar),
                        targets=("encode_step",),
                        source=base_ar,
                        role=bad_role,
                        stage_id=0,
                        model_role="ar_encoder",
                    )
                )
            assert key_exc.value.code == "invalid_request"
        assert (
            coord._manifest_key_for(
                PatchSpec(
                    patch_id="p-role",
                    module=f"{pkg}.ar",
                    instance_id="pipe-role",
                    generation=0,
                    base_hash=source_hash(base_ar),
                    targets=("encode_step",),
                    source=base_ar,
                    stage_id=0,
                    model_role="ar_encoder",
                )
            )
            == ar_key
        )

        def _compound(role: str, action: str) -> CompoundPatchSpec:
            if action == "create":
                stage0_edit = PatchSpec(
                    patch_id=f"p-{role}",
                    module=helper_name,
                    instance_id="pipe-role",
                    generation=0,
                    base_hash=None,
                    targets=(),
                    source="def offset(x):\n    return x + 7\n",
                    baseline_revision="rev-base",
                    candidate_revision="rev-cand",
                    role=role,
                    action="create",
                    stage_id=0,
                    model_role="ar_encoder",
                )
            else:
                stage0_edit = PatchSpec(
                    patch_id=f"p-{role}",
                    module=f"{pkg}.ar",
                    instance_id="pipe-role",
                    generation=0,
                    base_hash=source_hash(base_ar),
                    targets=("encode_step",),
                    source=base_ar.replace("+ 1", "+ 10"),
                    baseline_revision="rev-base",
                    candidate_revision="rev-cand",
                    role=role,
                    stage_id=0,
                    model_role="ar_encoder",
                )
            return CompoundPatchSpec(
                patch_id=f"p-{role}",
                edits=(
                    stage0_edit,
                    PatchSpec(
                        patch_id=f"p-{role}",
                        module=f"{pkg}.dit",
                        instance_id="pipe-role",
                        generation=0,
                        base_hash=source_hash(base_dit),
                        targets=("denoise_step",),
                        source=base_dit.replace("* 2", "* 5"),
                        baseline_revision="rev-base",
                        candidate_revision="rev-cand",
                        stage_id=1,
                        model_role="dit_diffusion",
                    ),
                ),
            )

        # Install: role='core' (edit) and role='all' (create) are refused before drain.
        for role, action in (("core", "edit"), ("all", "create")):
            res = coord.execute_install(
                Command(
                    "install",
                    f"tx-{role}",
                    f"tx-{role}",
                    monotonic() + 30.0,
                    coord.identity,
                    _compound(role, action).payload(),
                )
            )
            assert res["code"] == "invalid_request"
            assert res["phase"] == "rejected"
            assert f"role='worker' only (got {role!r})" in res["details"]["reason"]
            assert coord.draining is False
            assert coord.isolated is False
            assert svc0.prepared is None and svc1.prepared is None
            assert coord.runtime_manifest == baseline_manifest
            assert coord.artifact_id == expected_base_artifact
            assert ar_mod.encode_step(3) == 4
            assert dit_mod.denoise_step(3) == 6
            assert helper_name not in sys.modules
            assert helper_name not in svc0.endpoint.log.modules

        # Proof collection: the manifest is untouched and every proven key is a worker key.
        reboot = coord.boot()
        assert reboot["artifact_id"] == expected_base_artifact
        assert set(reboot["manifest_modules"]) == set(baseline_manifest)
        _, sources, structures = coord._collect_module_proofs()
        assert set(sources) == set(baseline_manifest)
        assert set(structures) == set(baseline_manifest)
        for mkey in sources:
            _, m_role, _ = coord._parse_manifest_key(mkey)
            assert m_role == "worker"

        # Uninstall: a worker compound patch still installs and unwinds cleanly, so the
        # removed-module loop never meets a key the parser rejects.
        cand_ar = base_ar.replace("+ 1", "+ 10")
        cand_dit = base_dit.replace("* 2", "* 5")
        worker_patch = CompoundPatchSpec(
            patch_id="p-worker",
            edits=(
                PatchSpec(
                    patch_id="p-worker",
                    module=f"{pkg}.ar",
                    instance_id="pipe-role",
                    generation=0,
                    base_hash=source_hash(base_ar),
                    targets=("encode_step",),
                    source=cand_ar,
                    baseline_revision="rev-base",
                    candidate_revision="rev-cand",
                    stage_id=0,
                    model_role="ar_encoder",
                ),
                PatchSpec(
                    patch_id="p-worker",
                    module=f"{pkg}.dit",
                    instance_id="pipe-role",
                    generation=0,
                    base_hash=source_hash(base_dit),
                    targets=("denoise_step",),
                    source=cand_dit,
                    baseline_revision="rev-base",
                    candidate_revision="rev-cand",
                    stage_id=1,
                    model_role="dit_diffusion",
                ),
            ),
        )
        res_in = coord.execute_install(
            Command(
                "install",
                "tx-worker",
                "tx-worker",
                monotonic() + 30.0,
                coord.identity,
                worker_patch.payload(),
            )
        )
        assert res_in["code"] == "ok"
        expected_cand_manifest = {ar_key: source_hash(cand_ar), dit_key: source_hash(cand_dit)}
        assert res_in["details"]["manifest_modules"] == expected_cand_manifest

        res_un = coord.execute_uninstall(
            Command(
                "uninstall",
                "tx-worker-un",
                "tx-worker-un",
                monotonic() + 30.0,
                coord.identity,
                {"patch_id": "p-worker"},
            )
        )
        assert res_un["code"] == "ok"
        assert res_un["phase"] == "committed"
        assert res_un["details"]["manifest_modules"] == baseline_manifest
        assert coord.runtime_manifest == baseline_manifest
        assert coord.artifact_id == expected_base_artifact
        assert ar_mod.encode_step(3) == 4
        assert dit_mod.denoise_step(3) == 6
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit", f"{pkg}.helper"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()





@pytest.mark.parametrize(
    "prepare_mode", [
        "match", "rank_mismatch", "first_rank_refuses", "omit_uninstall_proof",
        "foreign_uninstall_proof",
    ],
)
def test_multistage_class_update_uses_stage_rank_witness(tmp_path, monkeypatch, prepare_mode):
    pkg = "omni_multistage_class_update"
    root = tmp_path / pkg
    root.mkdir()
    (root / "__init__.py").write_text("")
    source = (
        "ACTIVE = True\n"
        "class Counter:\n"
        "    total: int\n"
        "    if ACTIVE:\n"
        "        def read(self):\n"
        "            return 1\n"
    )
    (root / "ar.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    name = f"{pkg}.ar"
    module = importlib.import_module(name)

    def participant(stage, model_role, rank):
        return StageParticipant(
            stage, model_role, rank, _make_service(stage, pkg, rank=rank),
            lambda: ResidencyWitness(stage, model_role, rank, 2000 + stage * 2 + rank,
                                     f"model-{stage}-{rank}", f"weights-{stage}-{rank}"),
            StageResetState(stage, model_role, has_kv_cache=stage == 0),
        )

    try:
        undo_fault = prepare_mode in ("omit_uninstall_proof", "foreign_uninstall_proof")
        matching = prepare_mode == "match" or undo_fault
        encoder_ranks = 1 if matching else 2
        p0 = participant(0, "ar_encoder", 0)
        p1 = participant(1, "dit_diffusion", 0)
        participants = [p0, p1]
        if not matching:
            follower = participant(0, "ar_encoder", 1)
            participants.append(follower)
            if prepare_mode == "rank_mismatch":
                original_prepare = follower.service.prepare

                def mismatched_prepare(command):
                    result = original_prepare(command)
                    assert "class_witness" in result
                    return {**result, "class_witness": "a" * 64}

                monkeypatch.setattr(follower.service, "prepare", mismatched_prepare)
            else:
                monkeypatch.setattr(p0.service, "prepare", lambda cmd: {
                    "rejection": encode(receipt(cmd, cmd.expected, "restart_required")),
                })
        coord = MultiStageCoordinator(
            minimax_h3_disaggregated_profile(encoder_ranks=encoder_ranks, dit_ranks=1),
            participants,
            [VersionedStageConnector("shm_stage0_to_stage1", src_stage_id=0,
                                     dst_stage_id=1, generation=0)],
            Identity("pipe-class", "lease-class", "pipeline", 0, "act-0"),
        )
        coord.boot()
        patch = PatchSpec(
            "class-change", name, "pipe-class", 0, source_hash(source), (),
            source.replace("total: int", "total: int | None").replace("return 1", "return 2"),
            stage_id=0, model_role="ar_encoder",
        )
        command = Command(
            "install", "class-install", "class-install", monotonic() + 10,
            coord.identity, patch.payload(),
        )
        result = coord.execute_install(command)
        if not matching:
            assert (result["code"], result["phase"]) == ("binding_mismatch", "rejected"), result
            assert coord.identity == command.expected and not coord.isolated
            assert all(p.service.prepared is None for p in participants)
            assert module.Counter.__annotations__["total"] is int
            assert module.Counter().read() == 1
            return

        key = module_key("worker", name, stage_id=0, model_role="ar_encoder")
        assert result["code"] == "ok", result
        assert result["details"]["annotation_writes"] == {key: {"Counter.total": ["class"]}}
        assert set(result["details"]["class_branches"][key]) == {"Counter.read"}
        assert module.Counter.__annotations__["total"] == int | None
        assert module.Counter().read() == 2
        if undo_fault:
            original_commit = p0.service.group_commit

            def invalid_proof(command):
                reply = decode(original_commit(command))
                details = reply["details"]
                if prepare_mode == "omit_uninstall_proof":
                    del details["class_branches"]
                    del details["annotation_writes"]
                else:
                    details["annotation_writes"][f"{pkg}.other"] = {"Counter.total": ["class"]}
                return encode(reply)

            with monkeypatch.context() as context:
                context.setattr(p0.service, "group_commit", invalid_proof)
                refused = coord.execute_uninstall(Command(
                    "uninstall", "missing-proof", "missing-proof", monotonic() + 10,
                    coord.identity, {"patch_id": patch.patch_id},
                ))
            assert (refused["code"], refused["phase"]) == ("in_doubt", "in_doubt"), refused
            reason = (
                "stage omitted the prepared class proof" if prepare_mode == "omit_uninstall_proof"
                else "stage class proof names an unedited module"
            )
            assert reason in refused["details"]["reason"]
            assert coord.isolated
            assert module.Counter.__annotations__["total"] == int | None
            assert module.Counter().read() == 2
            return

        undo = coord.execute_uninstall(Command(
            "uninstall", "class-uninstall", "class-uninstall", monotonic() + 10,
            coord.identity, {"patch_id": patch.patch_id},
        ))
        assert undo["code"] == "ok", undo
        assert undo["details"]["annotation_writes"] == {key: {"Counter.total": ["class"]}}
        assert set(undo["details"]["class_branches"][key]) == {"Counter.read"}
        assert module.Counter.__annotations__["total"] is int
        assert module.Counter().read() == 1
    finally:
        sys.modules.pop(name, None)
        sys.modules.pop(pkg, None)



def test_class_witness_binds_each_change_when_uninstalling_stacked_patches():
    module = SimpleNamespace(module=SimpleNamespace(__name__="stacked_module"))

    def annotation_change(before, after):
        update = SimpleNamespace(evidence=lambda: {"Counter.total": (before, after)})
        return SimpleNamespace(
            module=module,
            plan=SimpleNamespace(class_guards={}, field_annotations={"Counter": update}),
        )

    first = annotation_change("int", "str")
    second = annotation_change("str", "bytes")
    other = annotation_change("str", "float")

    witness = class_witness(([second, first], [], {}))
    assert witness != class_witness(([other, first], [], {}))
    assert witness != class_witness(([first], [], {}))
    assert witness != class_witness(([first, second], [], {}))


def test_prepare_refusal_on_another_stage_does_not_inherit_class_witness():
    coordinator = object.__new__(MultiStageCoordinator)
    parent = coordinator.identity = Identity("pipe", "lease", "pipeline", 0, "active")
    coordinator.isolated = False
    command = Command("install", "op", "tx", monotonic() + 10, parent, {})

    def cancel(_):
        first.prepared = None
        return True

    first = SimpleNamespace(
        prepared=command,
        prepare=lambda cmd: {"authorized": cmd.transaction_id, "class_witness": "a" * 64},
        cancel_prepare=cancel,
    )
    second = SimpleNamespace(
        prepare=lambda cmd: {"rejection": encode(receipt(cmd, cmd.expected, "restart_required"))},
    )
    p0 = SimpleNamespace(service=first, address=(0, "ar"), key=(0, "ar", 0))
    p1 = SimpleNamespace(service=second, address=(1, "dit"), key=(1, "dit", 0))
    refusal, _ = coordinator._prepare_mutation(
        command, [[(p0, command)], [(p1, command)]], [], monotonic(),
    )
    assert refusal["code"] == "restart_required"
    assert refusal["details"]["rejected_stage"] == [1, "dit", 0]
    assert first.prepared is None and not coordinator.isolated


@pytest.mark.parametrize("operation", ["install", "uninstall"])
@pytest.mark.parametrize(
    "scenario",
    [
        "prepare_isolated_endpoint",
        "prepare_isolated_non_in_doubt_rejection",
        "prepare_incomplete_cancel",
        "prepare_ordinary_conflict",
        "commit_isolated_endpoint",
        "commit_isolated_endpoint_non_in_doubt_error",
        "commit_explicit_in_doubt_exception",
        "commit_in_doubt_reply",
        "commit_incomplete_ok_missing_details",
        "commit_incomplete_ok_after_apply",
        "commit_malformed_bytes_reply",
        "commit_wrong_phase_ok_reply",
        "commit_foreign_transaction_ok_reply",
        "commit_stuck_cancel_prepare",
        "commit_ordinary_rollback",
    ],
)
def test_multistage_fail_closed_in_doubt_and_verified_rollback_matrix(
    tmp_path, monkeypatch, operation, scenario
):
    """Enforce fail-closed isolation on uncertain prepare/commit/cancel paths for both ops."""
    pkg = f"omni_ms_fc_{operation}_{scenario}"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_ar = "def encode_step(x):\n    return x + 1\n"
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    cand_ar = base_ar.replace("+ 1", "+ 10")
    cand_dit = base_dit.replace("* 2", "* 5")
    (pkg_dir / "ar.py").write_text(base_ar, encoding="utf-8")
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    ar_mod = importlib.import_module(f"{pkg}.ar")
    dit_mod = importlib.import_module(f"{pkg}.dit")

    try:
        profile = minimax_h3_disaggregated_profile(encoder_ranks=1, dit_ranks=1)
        svc0 = _make_service(0, pkg, rank=0)
        svc1 = _make_service(1, pkg, rank=0)
        participants = [
            StageParticipant(
                0,
                "ar_encoder",
                0,
                svc0,
                lambda: ResidencyWitness(0, "ar_encoder", 0, 9500, "ar-0", "wt-ar-0"),
                StageResetState(0, "ar_encoder", has_kv_cache=True),
            ),
            StageParticipant(
                1,
                "dit_diffusion",
                0,
                svc1,
                lambda: ResidencyWitness(1, "dit_diffusion", 0, 9501, "dit-0", "wt-dit-0"),
                StageResetState(1, "dit_diffusion", has_kv_cache=False),
            ),
        ]
        conn = VersionedStageConnector(
            "shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1, generation=0
        )
        ar_key = module_key("worker", f"{pkg}.ar", stage_id=0, model_role="ar_encoder")
        dit_key = module_key("worker", f"{pkg}.dit", stage_id=1, model_role="dit_diffusion")
        baseline_manifest = {ar_key: source_hash(base_ar), dit_key: source_hash(base_dit)}
        coord = MultiStageCoordinator(
            profile,
            participants,
            [conn],
            Identity("pipe-fc", "lease-fc", "pipeline", 0, "act-0"),
            allow_compound=True,
            baseline_modules=baseline_manifest,
        )
        coord.boot()

        def _install_payload(patch_id: str, generation: int) -> dict:
            return CompoundPatchSpec(
                patch_id=patch_id,
                edits=(
                    PatchSpec(
                        patch_id=patch_id,
                        module=f"{pkg}.ar",
                        instance_id="pipe-fc",
                        generation=generation,
                        base_hash=source_hash(base_ar),
                        targets=("encode_step",),
                        source=cand_ar,
                        baseline_revision="rev-base",
                        candidate_revision="rev-cand",
                        stage_id=0,
                        model_role="ar_encoder",
                    ),
                    PatchSpec(
                        patch_id=patch_id,
                        module=f"{pkg}.dit",
                        instance_id="pipe-fc",
                        generation=generation,
                        base_hash=source_hash(base_dit),
                        targets=("denoise_step",),
                        source=cand_dit,
                        baseline_revision="rev-base",
                        candidate_revision="rev-cand",
                        stage_id=1,
                        model_role="dit_diffusion",
                    ),
                ),
            ).payload()

        patches_state: dict[str, PatchHistory] = {}
        known_modules: dict[str, tuple[str, dict]] = {}
        if operation == "uninstall":
            setup_cmd = Command(
                "install",
                "tx-setup",
                "tx-setup",
                monotonic() + 30.0,
                coord.identity,
                _install_payload("p-fc", coord.identity.generation),
            )
            setup_res = coord.execute_install(setup_cmd)
            assert setup_res["code"] == "ok" and setup_res["phase"] == "committed"
            validated_setup, _ = validate_receipt(
                setup_cmd, encode(setup_res), {}, {}, coord.reset_items
            )
            known_modules = {
                k: (
                    validated_setup["details"]["source_hashes"][k],
                    validated_setup["details"]["bindings"][k],
                )
                for k in validated_setup["details"]["bindings"]
            }
            patches_state = {
                "p-fc": PatchHistory(
                    previous={
                        ar_key: (source_hash(base_ar), None),
                        dit_key: (source_hash(base_dit), None),
                    },
                    targets={
                        ar_key: ("encode_step",),
                        dit_key: ("denoise_step",),
                    },
                )
            }
            expected_ar_val, expected_dit_val = 13, 15
        else:
            expected_ar_val, expected_dit_val = 4, 6

        id_before = coord.identity
        gen_before = coord.pipeline_generation

        orig_svc0_cancel = svc0.cancel_prepare
        orig_svc1_prepare = svc1.prepare
        orig_svc1_commit = svc1.group_commit
        orig_svc1_cancel = svc1.cancel_prepare

        if scenario == "prepare_isolated_endpoint":
            svc1.endpoint._isolated = True
        elif scenario == "prepare_isolated_non_in_doubt_rejection":
            svc1.endpoint._isolated = True
            svc1.prepare = lambda cmd: {
                "rejection": encode(
                    receipt(
                        cmd,
                        cmd.expected,
                        "conflict",
                        phase="rejected",
                        details={"reason": "stage1 fake conflict while isolated"},
                    )
                )
            }
        elif scenario == "prepare_incomplete_cancel":
            svc0.cancel_prepare = lambda _cmd: False
            svc1.prepare = lambda cmd: {
                "rejection": encode(
                    receipt(
                        cmd,
                        cmd.expected,
                        "conflict",
                        phase="rejected",
                        details={"reason": "stage1 prepare conflict"},
                    )
                )
            }
        elif scenario == "prepare_ordinary_conflict":
            svc1.prepare = lambda cmd: {
                "rejection": encode(
                    receipt(
                        cmd,
                        cmd.expected,
                        "conflict",
                        phase="rejected",
                        details={"reason": "stage1 ordinary conflict"},
                    )
                )
            }
        elif scenario == "commit_isolated_endpoint":

            def _isolate_before_commit(cmd):
                svc1.endpoint._isolated = True
                return orig_svc1_commit(cmd)

            svc1.group_commit = _isolate_before_commit
        elif scenario == "commit_isolated_endpoint_non_in_doubt_error":

            def _isolated_runtime_boom(_cmd):
                svc1.endpoint._isolated = True
                raise RuntimeError("stage1 boom while isolated")

            svc1.group_commit = _isolated_runtime_boom
        elif scenario == "commit_explicit_in_doubt_exception":

            def _explicit_in_doubt(_cmd):
                raise BoxError("in_doubt", "stage1 verify_runtime uncertain")

            svc1.group_commit = _explicit_in_doubt
        elif scenario == "commit_in_doubt_reply":

            def _in_doubt_reply(cmd):
                return encode(
                    receipt(
                        cmd,
                        cmd.expected,
                        "in_doubt",
                        phase="in_doubt",
                        details={"reason": "stage1 commit returned in_doubt receipt"},
                    )
                )

            svc1.group_commit = _in_doubt_reply
        elif scenario == "commit_incomplete_ok_missing_details":

            def _incomplete_ok(_cmd):
                return encode({"schema_version": 1, "code": "ok"})

            svc1.group_commit = _incomplete_ok
        elif scenario == "commit_incomplete_ok_after_apply":

            def _incomplete_ok_after_apply(cmd):
                reply = decode(orig_svc1_commit(cmd))
                del reply["details"]
                return encode(reply)

            svc1.group_commit = _incomplete_ok_after_apply
        elif scenario == "commit_malformed_bytes_reply":

            def _malformed_reply(_cmd):
                return b"{not-valid-json"

            svc1.group_commit = _malformed_reply
        elif scenario == "commit_wrong_phase_ok_reply":

            def _wrong_phase_ok(cmd):
                return encode(
                    receipt(
                        cmd,
                        cmd.expected,
                        "ok",
                        phase="rejected",
                        details={},
                    )
                )

            svc1.group_commit = _wrong_phase_ok
        elif scenario == "commit_foreign_transaction_ok_reply":

            def _foreign_tx_ok(cmd):
                reply = decode(orig_svc1_commit(cmd))
                reply["transaction_id"] = "foreign-tx-id"
                return encode(reply)

            svc1.group_commit = _foreign_tx_ok
        elif scenario == "commit_stuck_cancel_prepare":

            def _ordinary_boom(_cmd):
                raise RuntimeError("stage1 commit boom")

            svc1.group_commit = _ordinary_boom
            svc1.cancel_prepare = lambda _cmd: False
        elif scenario == "commit_ordinary_rollback":

            def _ordinary_boom(_cmd):
                raise RuntimeError("stage1 commit boom")

            svc1.group_commit = _ordinary_boom

        if operation == "install":
            cmd = Command(
                "install",
                "tx-target",
                "tx-target",
                monotonic() + 30.0,
                coord.identity,
                _install_payload("p-fc", coord.identity.generation),
            )
            res = coord.execute_install(cmd)
        else:
            cmd = Command(
                "uninstall",
                "tx-target",
                "tx-target",
                monotonic() + 30.0,
                coord.identity,
                {"patch_id": "p-fc"},
            )
            res = coord.execute_uninstall(cmd)

        validate_receipt_header(cmd, encode(res))
        assert ar_mod.encode_step(3) == expected_ar_val
        assert dit_mod.denoise_step(3) == expected_dit_val

        if scenario == "prepare_ordinary_conflict":
            assert (res["code"], res["phase"]) == ("conflict", "rejected")
            assert coord.isolated is False
            assert coord.pipeline_generation == gen_before
            assert coord.identity == id_before
            assert svc0.prepared is None and svc1.prepared is None
            assert coord.admit_public_request("http", "POST", "/v1/videos/sync") == (True, 200)

            svc1.prepare = orig_svc1_prepare
            retry_cmd = Command(
                operation,
                "tx-retry",
                "tx-retry",
                monotonic() + 30.0,
                coord.identity,
                _install_payload("p-fc", coord.identity.generation)
                if operation == "install"
                else {"patch_id": "p-fc"},
            )
            retry_res = (
                coord.execute_install(retry_cmd)
                if operation == "install"
                else coord.execute_uninstall(retry_cmd)
            )
            assert (retry_res["code"], retry_res["phase"]) == ("ok", "committed")
            assert coord.pipeline_generation == gen_before + 1
            validate_receipt_header(retry_cmd, encode(retry_res))
        elif scenario == "commit_ordinary_rollback":
            assert (res["code"], res["phase"]) == ("rolled_back", "rolled_back")
            assert coord.isolated is False
            assert coord.pipeline_generation == gen_before + 1
            assert coord.identity.generation == gen_before + 1
            assert svc0.prepared is None and svc1.prepared is None
            assert coord.admit_public_request("http", "POST", "/v1/videos/sync") == (True, 200)
            validate_receipt(
                cmd, encode(res), patches_state, known_modules, coord.reset_items
            )

            svc1.group_commit = orig_svc1_commit
            retry_cmd = Command(
                operation,
                "tx-retry",
                "tx-retry",
                monotonic() + 30.0,
                coord.identity,
                _install_payload("p-fc", coord.identity.generation)
                if operation == "install"
                else {"patch_id": "p-fc"},
            )
            retry_res = (
                coord.execute_install(retry_cmd)
                if operation == "install"
                else coord.execute_uninstall(retry_cmd)
            )
            assert (retry_res["code"], retry_res["phase"]) == ("ok", "committed")
            assert coord.pipeline_generation == gen_before + 2
            validate_receipt_header(retry_cmd, encode(retry_res))
        else:
            assert (res["code"], res["phase"]) == ("in_doubt", "in_doubt")
            assert coord.isolated is True
            assert coord.pipeline_generation == gen_before
            assert coord.identity == id_before
            assert coord.admit_public_request("http", "POST", "/v1/videos/sync") == (False, 503)
            assert coord.admit_public_request("http", "GET", "/health") == (True, 200)
            if scenario == "prepare_incomplete_cancel":
                assert res["details"]["cleanup_errors"]
            elif scenario == "commit_stuck_cancel_prepare":
                assert any(
                    "still holds prepared transaction" in item
                    for item in res["details"]["rollback_errors"]
                )
            else:
                assert svc0.prepared is None and svc1.prepared is None

            svc0.cancel_prepare = orig_svc0_cancel
            svc1.prepare = orig_svc1_prepare
            svc1.group_commit = orig_svc1_commit
            svc1.cancel_prepare = orig_svc1_cancel

            followup_install = Command(
                "install",
                "tx-after-install",
                "tx-after-install",
                monotonic() + 30.0,
                coord.identity,
                _install_payload("p-after", coord.identity.generation),
            )
            followup_uninstall = Command(
                "uninstall",
                "tx-after-uninstall",
                "tx-after-uninstall",
                monotonic() + 30.0,
                coord.identity,
                {"patch_id": "p-fc"},
            )
            followup_reset = Command(
                "reset_state",
                "tx-after-reset",
                "tx-after-reset",
                monotonic() + 30.0,
                coord.identity,
                {},
            )
            for followup_cmd, executor in (
                (followup_install, coord.execute_install),
                (followup_uninstall, coord.execute_uninstall),
                (followup_reset, coord.execute_reset),
            ):
                blocked = executor(followup_cmd)
                assert (blocked["code"], blocked["phase"]) == ("in_doubt", "in_doubt")
                validate_receipt_header(followup_cmd, encode(blocked))
                assert coord.pipeline_generation == gen_before
                assert coord.identity == id_before
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()
