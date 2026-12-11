"""Unit tests for the #937 Ascend 910B1 vLLM-Omni pilot offline receipt auditor."""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import pytest

from tests.box.vllm_omni.media_parity import DecodedMedia

sys.path.insert(0, str(Path(__file__).resolve().parent / "vllm_omni"))
from audit_pilot import audit_pilot_bundle, build_receipt_index, write_replay_results  # noqa: E402

TARGET = (
    "vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral:"
    "minimax_h3_rf_v_to_x0"
)
ZERO = (
    "vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral:"
    "MiniMaxH3EulerAncestralEta0SchedulerAdapter.step_denoising"
)
MODULE = "vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral"
FUNC = "minimax_h3_rf_v_to_x0"

PARENT_HASH = "a" * 64
CANDIDATE_HASH = "b" * 64
NOOP_HASH = "d" * 64

# Every arm the runner boots records its own ``startup_s``. The paired timing
# artefact reads only ``cold-candidate``, so the values stay distinct to prove it
# does not fall back to another arm's measurement.
ARM_STARTUP_S = {
    "cold-parent-1": 400.0,
    "cold-parent-2": 410.0,
    "cold-candidate": 420.0,
    "hot": 430.0,
}


def _arm_startup_s(arm: str) -> float:
    """The distinct ``startup_s`` the receipt of ``arm`` records.

    The frozen arms keep the mapping above, which the paired-timing assertions
    compare verbatim. An extra ``cold-parent-N`` arm of the #1138 CUDA
    calibration boots its own service and therefore records its own startup too,
    so the fixture gives each one a distinct value instead of omitting the field.
    """
    if arm in ARM_STARTUP_S:
        return ARM_STARTUP_S[arm]
    # cold-parent-3 is the third cold boot of the campaign: 440.0, then 450.0, ...
    return 440.0 + 10.0 * (int(arm.removeprefix("cold-parent-")) - 3)

FOUR_RANK_TOPOLOGY = {
    "num_gpus": 4,
    "ulysses_degree": 4,
    "ring_degree": 1,
    "use_hsdp": True,
    "hsdp_shard_size": 4,
    "hsdp_replicate_size": 1,
    "offload_mode": "none",
}

TWO_RANK_TOPOLOGY = {
    "num_gpus": 2,
    "ulysses_degree": 2,
    "ring_degree": 1,
    "use_hsdp": False,
    "hsdp_shard_size": None,
    "hsdp_replicate_size": None,
    "offload_mode": "none",
}


def _media(px: int, sample: float) -> DecodedMedia:
    return DecodedMedia(
        video_frames=(bytes([px, px, px] * 4), bytes([px, px, px] * 4)),
        width=2,
        height=2,
        video_timestamps_s=(0.0, 0.0416667),
        video_duration_s=4.458,
        audio_samples=(sample, -sample, sample),
        audio_sample_rate=32000,
        audio_channels=2,
        audio_duration_s=4.45,
    )


def _check_receipt(
    *,
    calls: int = 8,
    zero_calls: int = 0,
    stage: int = 0,
    pid: int = 201,
    activation: str,
    generation: int,
    instance_id: str = "inst-hot",
    request_id: str,
    output_request_id: str,
    output_sha: str,
    world_size: int = 1,
    hsdp_shard: int | None = None,
    device_prefix: str = "npu",
) -> dict:
    ranks = list(range(world_size))
    participants = {}
    for rank in ranks:
        part = {
            "activation_id": activation,
            "operation_id": request_id,
            "stage_id": stage,
            "rank": rank,
            "pid": pid + rank,
            "device": f"{device_prefix}:{rank}",
            "witnesses": {TARGET: calls, ZERO: zero_calls},
        }
        if hsdp_shard is not None:
            part["hsdp_groups"] = [rank // hsdp_shard, rank % hsdp_shard]
        participants[f"stage{stage}/rank{rank}"] = part
    total = calls * world_size
    zero_total = zero_calls * world_size
    witnesses = {
        TARGET: {
            "hit": total > 0,
            "calls": total,
            "stage_id": stage,
            "rank": 0,
            "pid": pid,
        },
        ZERO: {
            "hit": zero_total > 0,
            "calls": zero_total,
            "stage_id": stage,
            "rank": 0,
            "pid": pid,
        },
    }
    details = {
        "stage_id": stage,
        "request_id": request_id,
        "output": {"sha256": output_sha, "request_id": output_request_id},
        "participants": participants,
        "witnesses": witnesses,
    }
    if world_size > 1:
        # The merged summary a multi-rank receipt carries; single-rank archives
        # predate these fields and must still replay.
        details["witness_policy"] = "all_ranks"
        for name, per_rank in ((TARGET, calls), (ZERO, zero_calls)):
            witnesses[name].update(
                {
                    "total_calls": per_rank * world_size,
                    "min_calls": per_rank,
                    "ranks_hit": [rank for rank in ranks if per_rank],
                    "expected_ranks": ranks,
                    "witness_uneven": False,
                    "policy_satisfied": per_rank > 0,
                }
            )
    return {
        "code": "ok",
        "operation": "check",
        "identity": {
            "activation_id": activation,
            "generation": generation,
            "instance_id": instance_id,
        },
        "details": details,
    }


def _output_request_id(name: str) -> str:
    return "video_sync-" + hashlib.sha256(name.encode()).hexdigest()[:16]


def _operation_receipt(
    operation: str,
    activation: str,
    generation: int,
    code_hash: str,
    *,
    instance_id: str = "inst-hot",
) -> dict:
    return {
        "code": "ok",
        "operation": operation,
        "identity": {
            "activation_id": activation,
            "generation": generation,
            "instance_id": instance_id,
        },
        "details": {"bindings": {MODULE: {FUNC: {"code_hash": code_hash}}}},
    }


def _startup(
    pid: int,
    *,
    world_size: int = 1,
    hsdp_shard: int | None = None,
    device_prefix: str = "npu",
) -> dict:
    """One arm's readiness record: the lead worker, plus every booted rank when multi-rank."""
    worker = {
        "stage_id": 0,
        "rank": 0,
        "pid": pid,
        "device": f"{device_prefix}:0",
        "enforce_eager": True,
        "diffusion_use_graph": False,
    }
    startup = {"stage_id": 0, "worker": worker}
    if world_size > 1:
        workers = []
        for rank in range(world_size):
            entry = {
                **worker,
                "rank": rank,
                "pid": pid + rank,
                "device": f"{device_prefix}:{rank}",
            }
            if hsdp_shard is not None:
                entry["hsdp_groups"] = [rank // hsdp_shard, rank % hsdp_shard]
            workers.append(entry)
        startup["workers"] = workers
    return startup


def _write_bundle(
    root: Path,
    *,
    world_size: int = 1,
    device_prefix: str | None = None,
    topology: dict | None = None,
    cold_parents: int = 2,
) -> dict[Path, DecodedMedia]:
    parent_media = _media(20, 0.25)
    cand_media = _media(90, 0.75)
    media_map: dict[Path, DecodedMedia] = {}
    clock = {
        "hostname": "npu-host",
        "kernel_boot_id": "boot-123",
        "clock_source": "CLOCK_MONOTONIC",
    }
    hsdp_shard = topology.get("hsdp_shard_size") if topology and topology.get("use_hsdp") else None
    prefix = device_prefix or "npu"

    def _stamp(doc: dict) -> dict:
        if device_prefix is not None:
            doc["device_prefix"] = device_prefix
        if topology is not None:
            doc["topology"] = topology
        return doc

    def _put(arm: str, filename: str, media: DecodedMedia) -> tuple[str, str]:
        path = root / arm / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"{arm}/{filename}".encode()
        path.write_bytes(payload)
        media_map[path] = media
        return str(path), hashlib.sha256(payload).hexdigest()

    def _arm_doc(arm: str, media: DecodedMedia, *, code_hash: str, pid: int) -> dict:
        path, sha = _put(arm, f"{arm}.mp4", media)
        return _stamp(
            {
                "arm": arm,
                "target": TARGET,
                "zero_target": ZERO,
                "host_clock": clock,
                "startup_s": _arm_startup_s(arm),
                "startup": _startup(
                    pid,
                    world_size=world_size,
                    hsdp_shard=hsdp_shard,
                    device_prefix=prefix,
                ),
                "code_hash": code_hash,
                "check_receipt": _check_receipt(
                    activation=f"act-{arm}",
                    generation=0,
                    instance_id=f"inst-{arm}",
                    request_id=f"req-{arm}",
                    output_request_id=_output_request_id(arm),
                    output_sha=sha,
                    pid=pid,
                    world_size=world_size,
                    hsdp_shard=hsdp_shard,
                    device_prefix=prefix,
                ),
                "mp4_path": path,
                "mp4_sha256": sha,
                "cleanup_ok": True,
                "cleanup_proof": {"domain_empty": True},
            }
        )

    for index in range(1, cold_parents + 1):
        arm = f"cold-parent-{index}"
        (root / arm).mkdir(parents=True, exist_ok=True)
        (root / arm / "evidence.json").write_text(
            json.dumps(_arm_doc(arm, parent_media, code_hash=PARENT_HASH, pid=101)),
            encoding="utf-8",
        )

    (root / "cold-candidate").mkdir(parents=True, exist_ok=True)
    (root / "cold-candidate" / "evidence.json").write_text(
        json.dumps(_arm_doc("cold-candidate", cand_media, code_hash=CANDIDATE_HASH, pid=102)),
        encoding="utf-8",
    )

    phases = {
        "base": (parent_media, "act-base", 0, "req-base"),
        "noop": (parent_media, "act-noop", 1, "req-noop"),
        "after_noop_undo": (parent_media, "act-undo", 2, "req-undo"),
        "visible": (cand_media, "act-visible", 3, "req-visible"),
        "restored": (parent_media, "act-restored", 5, "req-restored"),
    }
    steps: dict[str, dict] = {}
    shas: dict[str, str] = {}
    for step, (media, activation, generation, request_id) in phases.items():
        path, sha = _put("hot", f"hot_{step}.mp4", media)
        shas[step] = sha
        steps[step] = {
            "receipt": _check_receipt(
                activation=activation,
                generation=generation,
                request_id=request_id,
                output_request_id=_output_request_id(f"hot-{step}"),
                output_sha=sha,
                world_size=world_size,
                hsdp_shard=hsdp_shard,
                device_prefix=prefix,
            ),
            "mp4_path": path,
            "mp4_sha256": sha,
        }

    hot_doc = _stamp({
        "arm": "hot",
        "target": TARGET,
        "zero_target": ZERO,
        "host_clock": clock,
        "startup_s": ARM_STARTUP_S["hot"],
        "startup": _startup(
            201, world_size=world_size, hsdp_shard=hsdp_shard, device_prefix=prefix
        ),
        "async_videos_route_status": 404,
        "parent_code_hash": PARENT_HASH,
        "restored_code_hash": PARENT_HASH,
        "base": steps["base"],
        "noop": steps["noop"],
        "after_noop_undo": steps["after_noop_undo"],
        "visible": steps["visible"],
        "restored": steps["restored"],
        "noop_install": _operation_receipt("install", "act-noop", 1, NOOP_HASH),
        "noop_uninstall": _operation_receipt("uninstall", "act-undo", 2, PARENT_HASH),
        "visible_install": _operation_receipt("install", "act-visible", 3, CANDIDATE_HASH),
        "state_reset": _operation_receipt("reset_state", "act-reset", 4, PARENT_HASH),
        "visible_uninstall": _operation_receipt("uninstall", "act-restored", 5, PARENT_HASH),
        "inflight_drain": {
            "host_clock": clock,
            "inflight_server_admitted_monotonic": 100.0,
            "inflight_answered_monotonic": 110.0,
            "drain_window": {
                "started_monotonic": 105.0,
                "leases_drained_monotonic": 120.0,
                "settled_monotonic": 120.2,
            },
            "probe_503": {
                "status": 503,
                "sent_monotonic": 105.1,
                "answered_monotonic": 105.2,
            },
            "inflight_status": 200,
            "inflight_mp4_path": _put("hot", "inflight_old_activation.mp4", parent_media)[0],
            "inflight_mp4_sha256": None,
            "post_settle_server_admitted_monotonic": 120.3,
            "post_settle_status": 200,
            "post_settle_mp4_path": _put("hot", "post_settle_new_activation.mp4", cand_media)[0],
            "post_settle_mp4_sha256": None,
            "drain_install_receipt": {"code": "ok"},
            "drain_undo_receipt": {"code": "ok"},
        },
        "recoverable_refusal": {"code": "restart_required"},
        "post_refusal_models": {"code": "ok"},
        "cleanup_ok": True,
        "cleanup_proof": {"domain_empty": True},
    })
    inflight_path = Path(hot_doc["inflight_drain"]["inflight_mp4_path"])
    hot_doc["inflight_drain"]["inflight_mp4_sha256"] = hashlib.sha256(
        inflight_path.read_bytes()
    ).hexdigest()
    post_path = Path(hot_doc["inflight_drain"]["post_settle_mp4_path"])
    hot_doc["inflight_drain"]["post_settle_mp4_sha256"] = hashlib.sha256(
        post_path.read_bytes()
    ).hexdigest()
    (root / "hot" / "evidence.json").write_text(json.dumps(hot_doc), encoding="utf-8")

    (root / "graph-refusal").mkdir(parents=True, exist_ok=True)
    (root / "graph-refusal" / "evidence.json").write_text(
        json.dumps(
            _stamp(
                {
                    "arm": "graph-refusal",
                    "refused_code": "restart_required",
                    "cleanup_proof": {"domain_empty": True},
                }
            )
        ),
        encoding="utf-8",
    )

    (root / "fault-isolation").mkdir(parents=True, exist_ok=True)
    (root / "fault-isolation" / "evidence.json").write_text(
        json.dumps(
            _stamp(
                {
                    "arm": "fault-isolation",
                    "isolated_after_timeout": True,
                    "isolated_public_http_status": 503,
                    "cleanup_before_respawn": {"domain_empty": True},
                    "respawn_receipt": {"code": "ok"},
                    "post_respawn_models": {"code": "ok"},
                    "cleanup_ok": True,
                    "cleanup_proof": {"domain_empty": True},
                }
            )
        ),
        encoding="utf-8",
    )
    return media_map


def _audit(tmp_path: Path, media_map: dict[Path, DecodedMedia]) -> dict:
    return audit_pilot_bundle(tmp_path, decoder=lambda p: media_map[Path(p)])


def test_audit_passes_valid_six_arm_bundle(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]
    assert report["parity_rule"]["mode"] == "exact"
    assert report["rollback_verdict"] == "pass"
    assert report["expected_on_path_calls"] == 8
    assert report["checks"]["check_receipt_binding"] is True
    assert report["checks"]["media_digest_binding"] is True


def test_audit_marks_rollback_unattributable_when_noop_control_fails(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    media_map[tmp_path / "hot" / "hot_after_noop_undo.mp4"] = _media(35, 0.25)
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["rollback_verdict"] == "unattributable"
    assert report["checks"]["noop_control_passed"] is False


def test_audit_rejects_missing_noop_operation_receipts(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc.pop("noop_install")
    doc.pop("noop_uninstall")
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["rollback_verdict"] == "unattributable"
    assert report["checks"]["check_receipt_binding"] is False


def test_audit_rejects_check_receipt_swapped_between_phases(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["visible"]["receipt"] = doc["base"]["receipt"]
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert any("hot.visible" in failure for failure in report["failures"])


def test_audit_rejects_503_probe_outside_drain_window_or_different_boot(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["inflight_drain"]["probe_503"]["answered_monotonic"] = 121.0
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["inflight_drain_503_order"] is False


def test_audit_rejects_mismatched_media_digest(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    (tmp_path / "hot" / "hot_visible.mp4").write_bytes(b"tampered")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["media_digest_binding"] is False
    assert any("hot.visible" in failure and "sha256" in failure for failure in report["failures"])


def test_audit_rejects_missing_digest_on_inflight_capture(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["inflight_drain"].pop("inflight_mp4_sha256")
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert any("hot.inflight" in failure for failure in report["failures"])


def test_audit_rejects_vacuous_rollback_code_hashes(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    hot_doc = json.loads(hot_path.read_text(encoding="utf-8"))
    hot_doc.pop("parent_code_hash")
    hot_doc.pop("restored_code_hash")
    hot_path.write_text(json.dumps(hot_doc), encoding="utf-8")
    for arm in ("cold-parent-1", "cold-parent-2"):
        path = tmp_path / arm / "evidence.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc.pop("code_hash")
        path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["code_hashes_present"] is False
    assert report["rollback_verdict"] != "pass"


def test_audit_rejects_second_cold_parent_code_hash_mismatch(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    path = tmp_path / "cold-parent-2" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["code_hash"] = "c" * 64
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["code_hash_restored"] is False


def test_audit_rejects_probe_answered_before_sent(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["inflight_drain"]["probe_503"]["answered_monotonic"] = 105.05
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["inflight_drain_503_order"] is False


def test_audit_rejects_leases_drained_before_drain_start(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["inflight_drain"]["drain_window"]["leases_drained_monotonic"] = 104.0
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["inflight_drain_503_order"] is False


def test_audit_rejects_inflight_answered_before_drain_start(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["inflight_drain"]["inflight_answered_monotonic"] = 104.0
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["inflight_drain_503_order"] is False


def test_receipt_index_lists_bundle_files_without_absolute_paths(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    report = _audit(tmp_path, media_map)
    index = build_receipt_index(tmp_path, report)
    paths = {entry["path"] for entry in index["files"]}
    assert "hot/evidence.json" in paths
    assert "cold-parent-1/cold-parent-1.mp4" in paths
    assert "receipt_index.json" not in paths
    assert index["run"] == tmp_path.name
    assert index["audit"]["verified"] is True
    for entry in index["files"]:
        assert not Path(entry["path"]).is_absolute()
    for arm in index["arms"].values():
        assert arm["mp4_file"] is None or not Path(arm["mp4_file"]).is_absolute()


def test_receipt_index_records_the_files_it_excludes(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    report = _audit(tmp_path, media_map)
    (tmp_path / "full_audit.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "receipt_index.json").write_text("{}\n", encoding="utf-8")
    index = build_receipt_index(tmp_path, report)
    assert index["excluded"] == ["full_audit.json", "receipt_index.json"]
    paths = {entry["path"] for entry in index["files"]}
    assert paths.isdisjoint(index["excluded"])


def test_receipt_index_tracks_trials_rewritten_by_replay(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    report = _audit(tmp_path, media_map)
    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    stale_files = build_receipt_index(tmp_path, report)["files"]
    stale = {entry["path"]: entry["sha256"] for entry in stale_files}
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v2")
    final_files = build_receipt_index(tmp_path, report)["files"]
    final = {entry["path"]: entry["sha256"] for entry in final_files}
    shipped = hashlib.sha256((out / "trials.jsonl").read_bytes()).hexdigest()
    assert final["replay/results/trials.jsonl"] == shipped
    assert stale["replay/results/trials.jsonl"] != shipped


def test_replay_results_match_verifier_contract(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    report = _audit(tmp_path, media_map)
    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    for row in rows:
        for key in ("id", "status", "conclusion", "artifact_id", "source_record", "configuration"):
            assert key in row
        assert row["artifact_id"] == "box-vllm-omni-910b1-937-v1"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["verified"] is True
    assert summary["campaign"] == tmp_path.name


def test_audit_rejects_duplicate_output_request_id(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["visible"]["receipt"]["details"]["output"]["request_id"] = doc["base"]["receipt"][
        "details"
    ]["output"]["request_id"]
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert any("reused" in failure for failure in report["failures"])


def test_audit_marks_rollback_unattributable_when_noop_check_binding_fails(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["noop"]["receipt"]["details"]["stage_id"] = 1
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["rollback_verdict"] == "unattributable"
    assert report["checks"]["noop_control_passed"] is False


def test_audit_rejects_participant_witness_count_mismatch(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    participant = doc["visible"]["receipt"]["details"]["participants"]["stage0/rank0"]
    participant["witnesses"][TARGET] = 0
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert any("participant" in failure and "calls" in failure for failure in report["failures"])


def test_audit_rejects_state_reset_from_another_instance(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["state_reset"]["identity"]["instance_id"] = "inst-cold-parent-1"
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert any("state_reset" in failure for failure in report["failures"])


def test_replay_trials_keep_per_arm_results(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    fault_path = tmp_path / "fault-isolation" / "evidence.json"
    doc = json.loads(fault_path.read_text(encoding="utf-8"))
    doc["isolated_public_http_status"] = 200
    fault_path.write_text(json.dumps(doc), encoding="utf-8")

    report = _audit(tmp_path, media_map)
    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["fault-isolation"]["status"] == "fail"
    assert sum(row["status"] == "pass" for row in rows.values()) == 5
    assert rows["cold-parent-1"]["status"] == "pass"


def test_audit_rejects_hot_check_from_another_instance(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["visible"]["receipt"]["identity"]["instance_id"] = "inst-cold-parent-1"
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert any(
        "hot.visible" in failure and "different instance" in failure
        for failure in report["failures"]
    )


def test_audit_requires_base_instance_identity(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["base"]["receipt"]["identity"].pop("instance_id")
    doc["state_reset"]["identity"]["instance_id"] = "inst-cold-parent-1"
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert any("no instance identity" in failure for failure in report["failures"])


def test_replay_trials_mark_hot_fail_on_cleanup_or_route(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["cleanup_proof"]["domain_empty"] = False
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["hot"]["status"] == "fail"
    assert sum(row["status"] == "pass" for row in rows.values()) == 5

    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["cleanup_proof"] = {"domain_empty": True}
    doc["async_videos_route_status"] = 200
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["hot"]["status"] == "fail"
    assert sum(row["status"] == "pass" for row in rows.values()) == 5


def test_replay_trials_mark_hot_fail_on_drain_probe(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["inflight_drain"]["probe_503"]["status"] = 200
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["inflight_drain_503_order"] is False
    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["hot"]["status"] == "fail"
    assert "inflight_drain_503_order" in rows["hot"]["conclusion"]
    assert sum(row["status"] == "pass" for row in rows.values()) == 5


def test_audit_accepts_four_rank_witness_aggregation(tmp_path: Path):
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]
    assert report["expected_on_path_calls"] == 8
    assert report["checks"]["check_receipt_binding"] is True
    assert report["checks"]["cross_arm_backend_topology"] is True


def test_audit_rejects_rank_without_its_own_witness_calls(tmp_path: Path):
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    participant = doc["visible"]["receipt"]["details"]["participants"]["stage0/rank3"]
    participant["witnesses"][TARGET] = 0
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert any("stage0/rank3" in failure and "calls" in failure for failure in report["failures"])


def test_audit_rejects_rank_hsdp_group_identity_mismatch(tmp_path: Path):
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    path = tmp_path / "cold-parent-1" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    participant = doc["check_receipt"]["details"]["participants"]["stage0/rank2"]
    participant["hsdp_groups"] = [1, 0]
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert any("HSDP" in failure for failure in report["failures"])


def test_audit_rejects_mismatched_backend_across_arms(tmp_path: Path):
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    path = tmp_path / "cold-parent-1" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["device_prefix"] = "npu"
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["cross_arm_backend_topology"] is False
    assert any("device_prefix" in failure for failure in report["failures"])


def test_audit_replays_single_rank_archive_without_recorded_topology(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]
    assert report["checks"]["cross_arm_backend_topology"] is True
    assert report["checks"]["multi_rank_topology_recorded"] is True


def test_audit_rejects_multi_rank_bundle_without_recorded_topology(tmp_path: Path):
    """A multi-rank bundle may not take the legacy missing-topology path.

    Without ``num_gpus`` the independent expected-rank-set check has no
    expectation, so a four-rank receipt would skip it entirely.
    """
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    for arm in ("cold-parent-1", "cold-parent-2", "cold-candidate", "hot",
                "graph-refusal", "fault-isolation"):
        path = tmp_path / arm / "evidence.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc.pop("topology")
        path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["multi_rank_topology_recorded"] is False
    assert any(
        "topology" in failure and "multi-rank" in failure for failure in report["failures"]
    )
    for arm in ("cold-parent-1", "cold-parent-2", "cold-candidate", "hot",
                "graph-refusal", "fault-isolation"):
        assert any(f"arm {arm} " in failure for failure in report["failures"])


def test_audit_rejects_multi_rank_bundle_with_one_arm_missing_topology(tmp_path: Path):
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    path = tmp_path / "cold-candidate" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.pop("topology")
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["multi_rank_topology_recorded"] is False
    assert any("arm cold-candidate" in failure for failure in report["failures"])


def test_audit_rejects_multi_rank_startup_without_recorded_topology(tmp_path: Path):
    """Single-rank-looking receipts do not earn the legacy path when a startup booted many."""
    media_map = _write_bundle(tmp_path)
    path = tmp_path / "cold-parent-1" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    worker = doc["startup"]["worker"]
    doc["startup"]["workers"] = [worker, {**worker, "rank": 1, "pid": worker["pid"] + 1}]
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["multi_rank_topology_recorded"] is False
    assert any("arm cold-parent-1" in failure for failure in report["failures"])


def test_audit_rejects_startup_rank_set_that_disagrees_with_frozen_topology(tmp_path: Path):
    """A startup that booted four ranks may not replay against a two-rank topology.

    The expected rank set came from ``topology.num_gpus`` alone, so the recorded
    startup could boot a different number of ranks than the topology and the
    receipts claim, and the bundle still replayed as consistent.
    """
    media_map = _write_bundle(
        tmp_path, world_size=2, device_prefix="cuda", topology=TWO_RANK_TOPOLOGY
    )
    path = tmp_path / "cold-parent-1" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    worker = doc["startup"]["worker"]
    doc["startup"]["workers"] = [
        {**worker, "rank": rank, "pid": worker["pid"] + rank, "device": f"cuda:{rank}"}
        for rank in range(4)
    ]
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["multi_rank_startup_rank_set"] is False
    assert any(
        "arm cold-parent-1" in failure and "booted ranks [0, 1, 2, 3]" in failure
        for failure in report["failures"]
    )


def test_replay_trials_blame_the_hot_arm_for_its_own_startup_rank_set(tmp_path: Path):
    """A bundle-level refusal that names an arm must reach that arm's trial row.

    The message starts with ``startup:`` and carries none of the hot filters, so
    the per-arm index dropped it and wrote ``pass`` / ``verified`` for the very
    trial the bundle audit refused.
    """
    media_map = _write_bundle(
        tmp_path, world_size=2, device_prefix="cuda", topology=TWO_RANK_TOPOLOGY
    )
    path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    worker = doc["startup"]["worker"]
    doc["startup"]["workers"] = [
        {**worker, "rank": rank, "pid": worker["pid"] + rank, "device": f"cuda:{rank}"}
        for rank in range(4)
    ]
    path.write_text(json.dumps(doc), encoding="utf-8")

    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["multi_rank_startup_rank_set"] is False
    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["hot"]["status"] == "fail"
    assert "booted ranks [0, 1, 2, 3]" in rows["hot"]["conclusion"]
    for arm in ("cold-parent-1", "cold-parent-2", "cold-candidate", "graph-refusal",
                "fault-isolation"):
        assert rows[arm]["status"] == "pass", rows[arm]


def test_replay_trials_mark_every_arm_fail_on_a_cross_arm_mismatch(tmp_path: Path):
    """A cross-arm refusal invalidates the bundle, so it reaches every arm's row."""
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    path = tmp_path / "cold-parent-1" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["device_prefix"] = "npu"
    path.write_text(json.dumps(doc), encoding="utf-8")

    report = _audit(tmp_path, media_map)
    assert report["checks"]["cross_arm_backend_topology"] is False
    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    for arm, row in rows.items():
        assert row["status"] == "fail", arm
        assert "device_prefix" in row["conclusion"], arm


def test_audit_rejects_participant_pid_from_another_ranks_startup_worker(tmp_path: Path):
    """A participant may not borrow the PID of a different rank's startup worker.

    The PIDs stay distinct and positive and the startup lead stays bound, so only
    a per-rank binding to the startup record catches the swap.
    """
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    path = tmp_path / "cold-parent-1" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    participants = doc["check_receipt"]["details"]["participants"]
    rank1, rank2 = participants["stage0/rank1"], participants["stage0/rank2"]
    rank1["pid"], rank2["pid"] = rank2["pid"], rank1["pid"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert not any("share one PID" in failure for failure in report["failures"])
    for label in ("stage0/rank1", "stage0/rank2"):
        assert any(
            label in failure and "startup worker" in failure for failure in report["failures"]
        )


def test_audit_rejects_rank_reporting_no_hsdp_groups_under_an_hsdp_arm(tmp_path: Path):
    """An explicit "I have no HSDP groups" answer contradicts an HSDP topology."""
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    path = tmp_path / "cold-parent-1" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["check_receipt"]["details"]["participants"]["stage0/rank1"]["hsdp_groups"] = None
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert any(
        "stage0/rank1 reports no HSDP groups while the arm topology declares HSDP" in failure
        for failure in report["failures"]
    )


def test_audit_accepts_explicit_no_hsdp_groups_without_an_hsdp_arm(tmp_path: Path):
    media_map = _write_bundle(tmp_path)
    path = tmp_path / "cold-parent-1" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    for participant in doc["check_receipt"]["details"]["participants"].values():
        participant["hsdp_groups"] = None
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]
    assert report["checks"]["check_receipt_binding"] is True


def test_audit_accepts_a_two_by_two_hsdp_mesh(tmp_path: Path):
    topology = {**FOUR_RANK_TOPOLOGY, "hsdp_shard_size": 2, "hsdp_replicate_size": 2}
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=topology
    )
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]
    assert report["checks"]["hsdp_topology_consistent"] is True
    assert report["checks"]["check_receipt_binding"] is True


def test_audit_rejects_a_replicate_factor_that_disagrees_with_the_shard_factor(tmp_path: Path):
    """The recorded replicate factor must be num_gpus / hsdp_shard_size."""
    topology = {**FOUR_RANK_TOPOLOGY, "hsdp_shard_size": 2, "hsdp_replicate_size": 4}
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=topology
    )
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["hsdp_topology_consistent"] is False
    assert any("hsdp_replicate_size" in failure for failure in report["failures"])
    # The per-rank group check reads only the shard factor and stays untouched.
    assert report["checks"]["check_receipt_binding"] is True


def test_audit_rejects_a_replicate_factor_without_a_checkable_mesh(tmp_path: Path):
    topology = {**FOUR_RANK_TOPOLOGY, "hsdp_shard_size": None, "hsdp_replicate_size": 1}
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=topology
    )
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["hsdp_topology_consistent"] is False
    assert any(
        "without a mesh it can be checked against" in failure
        for failure in report["failures"]
    )


def test_audit_keeps_an_hsdp_record_without_a_replicate_factor(tmp_path: Path):
    topology = {
        key: value for key, value in FOUR_RANK_TOPOLOGY.items() if key != "hsdp_replicate_size"
    }
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=topology
    )
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]
    assert report["checks"]["hsdp_topology_consistent"] is True


def test_replay_trials_refuse_every_arm_on_a_rejected_hsdp_mesh(tmp_path: Path):
    """A mesh the auditor rejected for all six arms must fail all six trial rows.

    The refusal reached the bundle verdict only after the per-arm maps had been
    built, so the rows whose message filter never sees ``topology:`` replayed as
    ``pass`` / ``verified`` although the bundle was refused.
    """
    topology = {**FOUR_RANK_TOPOLOGY, "hsdp_shard_size": 2, "hsdp_replicate_size": 4}
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=topology
    )
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["hsdp_topology_consistent"] is False

    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert len(rows) == 6
    for arm, row in rows.items():
        assert row["status"] == "fail", arm
        assert "hsdp_replicate_size" in row["conclusion"], arm


def test_audit_rejects_rank_zero_only_observations_merged_by_any_rank(tmp_path: Path):
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    details = doc["visible"]["receipt"]["details"]
    details["witness_policy"] = "any_rank"
    for part in details["participants"].values():
        part["witnesses"][TARGET] = 8 if part["rank"] == 0 else 0
    details["witnesses"][TARGET].update(
        {
            "calls": 8,
            "hit": True,
            "total_calls": 8,
            "min_calls": 0,
            "ranks_hit": [0],
            "expected_ranks": [0, 1, 2, 3],
            "witness_uneven": True,
            "policy_satisfied": True,
        }
    )
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert any("all_ranks" in failure for failure in report["failures"])
    assert any("ranks_hit" in failure for failure in report["failures"])
    assert any("stage0/rank3" in failure and "calls" in failure for failure in report["failures"])


def test_audit_rejects_partial_rank_coverage_under_all_ranks(tmp_path: Path):
    media_map = _write_bundle(
        tmp_path, world_size=4, device_prefix="cuda", topology=FOUR_RANK_TOPOLOGY
    )
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    details = doc["visible"]["receipt"]["details"]
    assert details["witness_policy"] == "all_ranks"
    details["witnesses"][TARGET].update({"ranks_hit": [0], "policy_satisfied": False})
    hot_path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["check_receipt_binding"] is False
    assert any("ranks_hit" in failure for failure in report["failures"])
    assert any("policy_satisfied" in failure for failure in report["failures"])


def test_pilot_runner_requires_every_rank_to_witness_the_on_path_target():
    import run_omni_npu_pilot as pilot

    def receipt(*, policy: str, ranks_hit: list[int], satisfied: bool) -> dict:
        return {
            "code": "ok",
            "operation": "check",
            "details": {
                "witness_policy": policy,
                "witnesses": {
                    TARGET: {
                        "hit": True,
                        "calls": 8 * len(ranks_hit),
                        "min_calls": 8 if len(ranks_hit) == 4 else 0,
                        "ranks_hit": ranks_hit,
                        "expected_ranks": [0, 1, 2, 3],
                        "policy_satisfied": satisfied,
                    }
                },
            },
        }

    pilot._require_on_path_rank_coverage(
        receipt(policy="all_ranks", ranks_hit=[0, 1, 2, 3], satisfied=True),
        label="hot.base",
        num_gpus=4,
    )
    with pytest.raises(RuntimeError, match="all_ranks"):
        pilot._require_on_path_rank_coverage(
            receipt(policy="any_rank", ranks_hit=[0], satisfied=True),
            label="hot.base",
            num_gpus=4,
        )
    with pytest.raises(RuntimeError, match="policy_satisfied"):
        pilot._require_on_path_rank_coverage(
            receipt(policy="all_ranks", ranks_hit=[0], satisfied=False),
            label="hot.base",
            num_gpus=4,
        )
    with pytest.raises(RuntimeError, match="ranks_hit"):
        pilot._require_on_path_rank_coverage(
            receipt(policy="all_ranks", ranks_hit=[0, 1], satisfied=True),
            label="hot.base",
            num_gpus=4,
        )


def test_pilot_runner_records_the_frozen_topology():
    import run_omni_npu_pilot as pilot

    assert pilot._frozen_topology(
        device_prefix="cuda",
        num_gpus=4,
        ulysses_degree=4,
        ring_degree=1,
        use_hsdp=True,
        hsdp_shard_size=4,
        hsdp_replicate_size=1,
        offload_mode="none",
    ) == {
        "device_prefix": "cuda",
        "num_gpus": 4,
        "ulysses_degree": 4,
        "ring_degree": 1,
        "use_hsdp": True,
        "hsdp_shard_size": 4,
        "hsdp_replicate_size": 1,
        "offload_mode": "none",
    }


def test_pilot_runner_builds_cuda_and_hsdp_config():
    import run_omni_npu_pilot as pilot

    npu_cfg = pilot._build_config("/models/MiniMax-H3")
    assert "PYTORCH_NPU_ALLOC_CONF" in npu_cfg.env
    assert "PYTORCH_CUDA_ALLOC_CONF" not in npu_cfg.env
    assert npu_cfg.engine_args["diffusion_offload_config"]["mode"] == "layer"
    assert "use_hsdp" not in npu_cfg.engine_args

    cuda_cfg = pilot._build_config(
        "/models/MiniMax-H3",
        device_prefix="cuda",
        num_gpus=4,
        ulysses_degree=4,
        use_hsdp=True,
        hsdp_shard_size=4,
        hsdp_replicate_size=1,
        offload_mode="none",
    )
    assert "PYTORCH_CUDA_ALLOC_CONF" in cuda_cfg.env
    assert "PYTORCH_NPU_ALLOC_CONF" not in cuda_cfg.env
    assert "diffusion_offload_config" not in cuda_cfg.engine_args
    assert cuda_cfg.engine_args["use_hsdp"] is True
    assert cuda_cfg.engine_args["hsdp_shard_size"] == 4
    assert cuda_cfg.engine_args["hsdp_replicate_size"] == 1
    assert cuda_cfg.engine_args["ulysses_degree"] == 4
    assert cuda_cfg.effective_engine_args("cuda")["worker_extension_cls"].endswith(
        "CudaDiffusionWorkerExtension"
    )


@pytest.mark.parametrize(
    "case",
    [
        "missing_capture",
        "missing_recorded_sha256",
        "non_hex_recorded_sha256",
        "sha_mismatch",
    ],
)
def test_replay_trials_refuse_every_arm_when_a_capture_cannot_be_bound(tmp_path: Path, case: str):
    """A bundle refused by the media-digest binding must still record why it failed.

    The media-digest early return refuses the bundle before any decode, so it is
    the path that most needs a trial index: an unbound capture invalidates the
    whole bundle rather than one arm, so every row is written and every row is
    fail. Every arm reaches ``_arm_result`` through ``write_replay_results``.
    """
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    if case == "missing_capture":
        (tmp_path / "hot" / "hot_visible.mp4").unlink()
    elif case == "missing_recorded_sha256":
        doc = json.loads(hot_path.read_text(encoding="utf-8"))
        doc["visible"].pop("mp4_sha256")
        hot_path.write_text(json.dumps(doc), encoding="utf-8")
    elif case == "non_hex_recorded_sha256":
        doc = json.loads(hot_path.read_text(encoding="utf-8"))
        doc["visible"]["mp4_sha256"] = "not-a-sha256"
        hot_path.write_text(json.dumps(doc), encoding="utf-8")
    else:
        (tmp_path / "hot" / "hot_visible.mp4").write_bytes(b"tampered")

    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["media_digest_binding"] is False
    assert any("hot.visible" in failure for failure in report["failures"])

    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    assert (out / "trials.jsonl").is_file()
    assert (out / "summary.json").is_file()
    rows = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    for row in rows:
        assert row["status"] == "fail", row
        assert "hot.visible" in row["conclusion"], row
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["verified"] is False
    assert summary["rollback_verdict"] == "unattributable"


# --- #1138: the CUDA contract needs four independent cold parents ---------------


def _cold_pair_labels(count: int) -> set[str]:
    arms = [f"cold-parent-{index}" for index in range(1, count + 1)]
    return {
        f"cold_parent_{ref.removeprefix('cold-parent-')}_vs_{cand.removeprefix('cold-parent-')}"
        for index, ref in enumerate(arms)
        for cand in arms[index + 1 :]
    }


def test_four_cold_parents_derive_six_cold_pairs(tmp_path: Path):
    """Every discovered cold parent feeds the rule, so four parents give six pairs."""
    media_map = _write_bundle(tmp_path, cold_parents=4)
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]
    assert report["parity_rule"]["cold_pair_count"] == 6
    assert report["checks"]["cold_baseline_parity"] is True
    assert _cold_pair_labels(4) <= set(report["comparisons"])

    for arm in ("cold-parent-3", "cold-parent-4"):
        assert arm in report["arm_checks"]
        assert arm in report["arm_failures"]
    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-cuda-1138-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert len(rows) == 8
    assert rows["cold-parent-4"]["status"] == "pass"


def test_an_extra_cold_parent_is_bound_instead_of_dropped(tmp_path: Path):
    """A third cold parent must reach the media digest binding and the per-arm maps."""
    media_map = _write_bundle(tmp_path, cold_parents=3)
    (tmp_path / "cold-parent-3" / "cold-parent-3.mp4").write_bytes(b"tampered")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["media_digest_binding"] is False
    assert any(
        "cold-parent-3" in failure and "sha256" in failure for failure in report["failures"]
    )
    assert "cold-parent-3" in report["arm_failures"]


def test_an_extra_cold_parent_must_agree_on_the_parent_code_hash(tmp_path: Path):
    """A parent hash mismatch must reach the bundle verdict and that parent's own row.

    ``checks["code_hash_restored"]`` names no arm, so the bundle-level refusal
    alone left ``cold-parent-3`` written to ``trials.jsonl`` as ``pass`` /
    ``verified`` while the bundle was refused.
    """
    media_map = _write_bundle(tmp_path, cold_parents=3)
    path = tmp_path / "cold-parent-3" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["code_hash"] = "c" * 64
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["code_hash_restored"] is False
    assert report["arm_checks"]["cold-parent-3"]["code_hash_restored"] is False
    assert any(
        "cold-parent-3" in failure and PARENT_HASH in failure
        for failure in report["arm_failures"]["cold-parent-3"]
    )

    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-cuda-1138-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["cold-parent-3"]["status"] == "fail"
    assert "code_hash" in rows["cold-parent-3"]["conclusion"]
    assert rows["cold-parent-1"]["status"] == "pass"
    assert rows["cold-parent-2"]["status"] == "pass"


def test_cold_parents_served_by_one_boot_are_not_independent(tmp_path: Path):
    """Four requests from two boots must not clear a four-parent floor.

    Parents 1, 3 and 4 share one instance and one activation but carry distinct
    inference request ids, so counting ``cold-parent-N`` directories admits six
    pairs built from two boot identities and measures request-to-request
    variation instead of cold-start variation. Independence is keyed on the
    launch identity the cold receipts retain, never on the media: the parents
    here decode to identical bytes, which independent cold starts may also do.
    """
    media_map = _write_bundle(tmp_path, cold_parents=4)
    first = json.loads((tmp_path / "cold-parent-1" / "evidence.json").read_text(encoding="utf-8"))
    instance = first["check_receipt"]["identity"]["instance_id"]
    activation = first["check_receipt"]["identity"]["activation_id"]
    for arm in ("cold-parent-3", "cold-parent-4"):
        path = tmp_path / arm / "evidence.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["check_receipt"]["identity"]["instance_id"] = instance
        doc["check_receipt"]["identity"]["activation_id"] = activation
        for participant in doc["check_receipt"]["details"]["participants"].values():
            participant["activation_id"] = activation
        path.write_text(json.dumps(doc), encoding="utf-8")

    report = audit_pilot_bundle(
        tmp_path, decoder=lambda p: media_map[Path(p)], min_cold_parents=4
    )
    assert report["verified"] is False
    assert report["checks"]["cold_parent_independent"] is False
    assert report["parity_rule"] == {}
    for arm in ("cold-parent-3", "cold-parent-4"):
        assert any(
            arm in failure and instance in failure
            for failure in report["arm_failures"][arm]
        ), arm
        assert report["arm_checks"][arm]["cold_parent_independent"] is False
    assert report["arm_failures"]["cold-parent-1"] == [report["failures"][0]]
    assert report["arm_failures"]["cold-parent-2"] == [report["failures"][0]]


def test_a_cold_parent_generated_from_another_seed_is_refused(tmp_path: Path):
    """A parent served a different generation request must not enter calibration.

    Only the seed differs, and that other seed really does change the decoded
    audio, so without the recorded-request comparison the bundle is accepted and
    an audio tolerance of 0.3 is frozen from variation that is not cold-start
    variation.
    """
    media_map = _write_bundle(tmp_path, cold_parents=3)
    request = {
        "width": 672,
        "height": 384,
        "aspect_ratio": "16:9",
        "fps": 24,
        "num_inference_steps": 4,
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "seed": 1101,
        "extra_params": {"task": "t2va", "duration": 4.0},
        "prompt": "In a snowy blue-purple forest, Ori walks past a sleeping giant.",
    }
    for index in (1, 2, 3):
        path = tmp_path / f"cold-parent-{index}" / "evidence.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["request_fields"] = dict(request)
        path.write_text(json.dumps(doc), encoding="utf-8")
    path = tmp_path / "cold-parent-3" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["request_fields"]["seed"] = 1200
    path.write_text(json.dumps(doc), encoding="utf-8")
    media_map[tmp_path / "cold-parent-3" / "cold-parent-3.mp4"] = _media(20, 0.45)

    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["cold_parent_request_fields"] is False
    assert report["parity_rule"] == {}
    assert any("cold-parent-3" in failure and "seed" in failure for failure in report["failures"])
    assert "seed" in report["arm_failures"]["cold-parent-3"][-1]
    assert report["arm_checks"]["cold-parent-3"]["cold_parent_request_fields"] is False
    for arm in ("cold-parent-1", "cold-parent-2"):
        assert report["arm_failures"][arm] == [report["failures"][0]], arm


@pytest.mark.parametrize("recorded", [None, {}], ids=["missing", "empty"])
def test_four_cold_parents_without_a_recorded_request_are_refused(
    tmp_path: Path, recorded: dict | None
):
    """A raised floor must not accept cold parents that record no request at all.

    With no arm recording ``request_fields`` the present set is empty and the
    legacy compatibility lets the bundle through, so the six cold-to-cold pairs
    prove nothing about one frozen input; an empty mapping states no more than a
    missing one. That compatibility belongs to the legacy two-arm replay, so a
    CUDA calibration refuses the bundle and names every arm.
    """
    media_map = _write_bundle(tmp_path, cold_parents=4)
    for index in (1, 2, 3, 4):
        path = tmp_path / f"cold-parent-{index}" / "evidence.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        if recorded is not None:
            doc["request_fields"] = dict(recorded)
        path.write_text(json.dumps(doc), encoding="utf-8")

    report = audit_pilot_bundle(
        tmp_path, decoder=lambda p: media_map[Path(p)], min_cold_parents=4
    )
    assert report["verified"] is False
    assert report["checks"]["cold_parent_request_fields"] is False
    assert report["parity_rule"] == {}
    for index in (1, 2, 3, 4):
        arm = f"cold-parent-{index}"
        assert report["arm_checks"][arm]["cold_parent_request_fields"] is False
        assert any(
            arm in failure and "frozen generation request" in failure
            for failure in report["arm_failures"][arm]
        ), arm


def test_four_cold_parents_recording_one_request_still_calibrate(tmp_path: Path):
    """A raised floor still calibrates when every parent records the same request."""
    media_map = _write_bundle(tmp_path, cold_parents=4)
    request = {
        "width": 672,
        "height": 384,
        "aspect_ratio": "16:9",
        "fps": 24,
        "num_inference_steps": 4,
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "seed": 1101,
        "extra_params": {"task": "t2va", "duration": 4.0},
        "prompt": "In a snowy blue-purple forest, Ori walks past a sleeping giant.",
    }
    for index in (1, 2, 3, 4):
        path = tmp_path / f"cold-parent-{index}" / "evidence.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["request_fields"] = dict(request)
        path.write_text(json.dumps(doc), encoding="utf-8")

    report = audit_pilot_bundle(
        tmp_path, decoder=lambda p: media_map[Path(p)], min_cold_parents=4
    )
    assert report["verified"] is True, report["failures"]
    assert report["parity_rule"]["cold_pair_count"] == 6
    assert report["parity_rule"]["mode"] == "exact"
    assert report["arm_failures"] == {arm: [] for arm in report["arm_failures"]}


def test_bundle_below_the_required_cold_parent_minimum_is_refused(tmp_path: Path):
    """A raised minimum names how many cold parents the bundle has and how many it needs."""
    media_map = _write_bundle(tmp_path)
    report = audit_pilot_bundle(
        tmp_path, decoder=lambda p: media_map[Path(p)], min_cold_parents=4
    )
    assert report["verified"] is False
    assert report["checks"]["cold_parent_minimum"] is False
    assert report["parity_rule"] == {}
    message = report["failures"][0]
    assert "carries 2 cold-parent" in message
    assert "requires at least 4" in message
    assert "cold-parent-1" in message and "cold-parent-2" in message


def test_default_minimum_keeps_a_two_parent_archive_replaying(tmp_path: Path):
    """The #937 Ascend archive carries two cold parents and must stay accepted."""
    assert inspect.signature(audit_pilot_bundle).parameters["min_cold_parents"].default == 2
    media_map = _write_bundle(tmp_path)
    report = audit_pilot_bundle(
        tmp_path, decoder=lambda p: media_map[Path(p)], min_cold_parents=2
    )
    assert report["verified"] is True, report["failures"]
    assert report["parity_rule"]["cold_pair_count"] == 1
    assert report["parity_rule"]["mode"] == "exact"


# --- #1366: the paired cold-restart vs hot-switch timing -----------------------


def test_audit_emits_paired_switch_timing_from_the_receipts(tmp_path: Path):
    """The paired timing is derived from recorded fields, not from prose."""
    media_map = _write_bundle(tmp_path)
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]
    assert report["checks"]["paired_switch_timing"] is True

    timing = report["paired_switch_timing"]
    assert timing["cold_restart_source"] == "cold-candidate/evidence.json:startup_s"
    assert "inflight_drain.drain_window" in timing["hot_switch_source"]
    # Only the cold-candidate arm's own startup_s counts as the cold restart.
    assert timing["cold_restart_s"] == ARM_STARTUP_S["cold-candidate"]
    # The hot switch is the drain window itself: started -> settled.
    assert timing["hot_switch_s"] == pytest.approx(120.2 - 105.0)
    # The two sides are not a like-for-like pair, so no ratio of them is derived.
    assert "cold_over_hot_ratio" not in timing


def test_replay_results_carry_paired_switch_timing(tmp_path: Path):
    """Both the trial rows and the summary carry the same artefact."""
    media_map = _write_bundle(tmp_path)
    report = _audit(tmp_path, media_map)
    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")

    rows = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    for row in rows:
        assert row["paired_switch_timing"] == report["paired_switch_timing"], row["id"]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["paired_switch_timing"] == report["paired_switch_timing"]
    assert summary["checks"]["paired_switch_timing"] is True


def test_audit_rejects_paired_switch_timing_when_cold_startup_is_absent(tmp_path: Path):
    """No recorded cold restart means no paired timing, not a substituted one."""
    media_map = _write_bundle(tmp_path)
    path = tmp_path / "cold-candidate" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.pop("startup_s")
    path.write_text(json.dumps(doc), encoding="utf-8")

    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["paired_switch_timing"] is False
    timing = report["paired_switch_timing"]
    assert timing["cold_restart_s"] is None
    assert "cold_over_hot_ratio" not in timing
    # The hot side is still measured; only the pairing is refused.
    assert timing["hot_switch_s"] == pytest.approx(120.2 - 105.0)
    assert any(
        "paired_switch_timing" in failure and "cold-candidate" in failure
        for failure in report["failures"]
    )

    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["cold-candidate"]["status"] == "fail"
    assert "paired_switch_timing" in rows["cold-candidate"]["conclusion"]


def test_audit_rejects_paired_switch_timing_when_cold_startup_is_not_positive(tmp_path: Path):
    """A present but non-positive startup_s is not a measurement."""
    media_map = _write_bundle(tmp_path)
    path = tmp_path / "cold-candidate" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["startup_s"] = 0.0
    path.write_text(json.dumps(doc), encoding="utf-8")

    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["paired_switch_timing"] is False
    assert report["paired_switch_timing"]["cold_restart_s"] is None
    assert any("paired_switch_timing" in failure for failure in report["failures"])


def test_audit_rejects_paired_switch_timing_when_the_drain_window_is_not_ordered(tmp_path: Path):
    """A drain window that is not a forward interval yields no hot-switch time."""
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["inflight_drain"]["drain_window"]["settled_monotonic"] = 119.0
    hot_path.write_text(json.dumps(doc), encoding="utf-8")

    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["paired_switch_timing"] is False
    timing = report["paired_switch_timing"]
    assert timing["hot_switch_s"] is None
    assert "cold_over_hot_ratio" not in timing
    assert any(
        "paired_switch_timing" in failure and "drain_window" in failure
        for failure in report["failures"]
    )

    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["hot"]["status"] == "fail"
    assert "paired_switch_timing" in rows["hot"]["conclusion"]


def test_audit_artefact_presents_no_unqualified_cold_over_hot_ratio(tmp_path: Path):
    """The two sides are not like-for-like, so the artefact derives no ratio.

    ``cold_restart_s`` runs from ``Box(lab)`` construction to a ready service and
    ``hot_switch_s`` ends at the hot arm's ``settled_monotonic``; neither endpoint
    is a request succeeding and the two arms do not share a trigger. A ratio may
    only be emitted when both arms record the same trigger and the same endpoint,
    the first successful probe after that trigger, and no receipt records that
    pair.
    """
    media_map = _write_bundle(tmp_path)
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]

    timing = report["paired_switch_timing"]
    assert "cold_over_hot_ratio" not in timing
    assert [key for key in timing if "ratio" in key] == []
    assert timing["recovery_comparison"] is False
    # Each side states what it measures, so the pair cannot be read as comparable.
    assert "Box(lab)" in timing["cold_restart_measures"]
    assert "drain" in timing["hot_switch_measures"]

    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    for row in rows:
        assert "cold_over_hot_ratio" not in row["paired_switch_timing"], row["id"]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert "cold_over_hot_ratio" not in summary["paired_switch_timing"]


def test_audit_reports_the_drain_settle_split_and_the_cold_startup_spread(tmp_path: Path):
    """The useful numbers are the hot split and the cold spread, not single samples."""
    media_map = _write_bundle(tmp_path)
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]

    timing = report["paired_switch_timing"]
    # The drain window splits at leases_drained into the lease wait and the settle.
    assert timing["hot_drain_wait_s"] == pytest.approx(120.0 - 105.0)
    assert timing["hot_settle_s"] == pytest.approx(120.2 - 120.0)
    assert timing["hot_drain_wait_s"] + timing["hot_settle_s"] == pytest.approx(
        timing["hot_switch_s"]
    )
    # The cold spread reads every arm's own startup_s and never feeds cold_restart_s.
    assert timing["cold_startup_s_by_arm"] == ARM_STARTUP_S
    assert timing["cold_startup_spread_s"] == {"min": 400.0, "max": 430.0}
    assert timing["cold_restart_s"] == ARM_STARTUP_S["cold-candidate"]

    # A refused drain window yields no split either, not a partial one.
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["inflight_drain"]["drain_window"]["settled_monotonic"] = 119.0
    hot_path.write_text(json.dumps(doc), encoding="utf-8")

    refused = _audit(tmp_path, media_map)
    assert refused["checks"]["paired_switch_timing"] is False
    assert refused["paired_switch_timing"]["hot_drain_wait_s"] is None
    assert refused["paired_switch_timing"]["hot_settle_s"] is None


def test_audit_rejects_a_boolean_cold_startup_as_a_measurement(tmp_path: Path):
    """A boolean ``startup_s`` is a flag, never a measurement: neither 1 nor 0.

    ``bool`` subclasses ``int``, so an ``isinstance(x, (int, float))`` guard reads
    ``startup_s: true`` as one second and ``startup_s: false`` as zero. Both are
    refused, and neither reaches the cold spread.
    """
    media_map = _write_bundle(tmp_path)
    path = tmp_path / "cold-candidate" / "evidence.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["startup_s"] = True
    path.write_text(json.dumps(doc), encoding="utf-8")
    hot_path = tmp_path / "hot" / "evidence.json"
    hot_doc = json.loads(hot_path.read_text(encoding="utf-8"))
    hot_doc["startup_s"] = False
    hot_path.write_text(json.dumps(hot_doc), encoding="utf-8")

    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["paired_switch_timing"] is False
    timing = report["paired_switch_timing"]
    assert timing["cold_restart_s"] is None
    # The hot side is still measured, so the refusal is the cold side alone.
    assert timing["hot_switch_s"] == pytest.approx(120.2 - 105.0)
    # Neither boolean enters the spread, and no arm falls back to another arm.
    assert "cold-candidate" not in timing["cold_startup_s_by_arm"]
    assert "hot" not in timing["cold_startup_s_by_arm"]
    assert timing["cold_startup_spread_s"] == {"min": 400.0, "max": 410.0}
    assert any(
        "paired_switch_timing" in failure and "cold-candidate" in failure
        for failure in report["failures"]
    )

    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["cold-candidate"]["status"] == "fail"
    assert "paired_switch_timing" in rows["cold-candidate"]["conclusion"]


def test_audit_rejects_a_boolean_drain_window_mark(tmp_path: Path):
    """A boolean monotonic mark is a flag, never a timestamp on the clock."""
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    doc["inflight_drain"]["drain_window"]["started_monotonic"] = True
    hot_path.write_text(json.dumps(doc), encoding="utf-8")

    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["paired_switch_timing"] is False
    timing = report["paired_switch_timing"]
    assert timing["hot_switch_s"] is None
    assert timing["hot_drain_wait_s"] is None
    assert timing["hot_settle_s"] is None
    # The cold side is still measured, so the refusal is the hot side alone.
    assert timing["cold_restart_s"] == ARM_STARTUP_S["cold-candidate"]
    assert any(
        "paired_switch_timing" in failure and "drain_window" in failure
        for failure in report["failures"]
    )

    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["hot"]["status"] == "fail"
    assert "paired_switch_timing" in rows["hot"]["conclusion"]


# --- #1359 + #1366: the two features on one bundle -----------------------------


def test_extra_cold_parents_join_the_cold_startup_spread(tmp_path: Path):
    """A discovered cold parent boots a service, so its startup joins the spread.

    The paired timing was written against the frozen six arms, but a bundle that
    carries more cold parents boots one more service per arm, and a spread
    computed from a subset of the campaign would report a cold figure that is not
    the campaign's. ``cold_restart_s`` stays the cold-candidate arm's own value
    and is never fed by the spread.
    """
    media_map = _write_bundle(tmp_path, cold_parents=4)
    report = _audit(tmp_path, media_map)
    assert report["verified"] is True, report["failures"]

    timing = report["paired_switch_timing"]
    assert timing["cold_startup_s_by_arm"] == {
        **ARM_STARTUP_S,
        "cold-parent-3": _arm_startup_s("cold-parent-3"),
        "cold-parent-4": _arm_startup_s("cold-parent-4"),
    }
    assert timing["cold_startup_spread_s"] == {
        "min": ARM_STARTUP_S["cold-parent-1"],
        "max": _arm_startup_s("cold-parent-4"),
    }
    assert timing["cold_restart_s"] == ARM_STARTUP_S["cold-candidate"]


def test_a_cold_parent_refusal_still_reports_the_paired_timing(tmp_path: Path):
    """A bundle refused on its cold parents still carries the timing artefact.

    The cold-parent refusals return before the rule is derived, so they must
    still emit the same artefact the media refusal does: a trial row that reads
    ``paired_switch_timing`` must not find it empty because another check refused
    the bundle first.
    """
    media_map = _write_bundle(tmp_path)
    report = audit_pilot_bundle(
        tmp_path, decoder=lambda p: media_map[Path(p)], min_cold_parents=4
    )
    assert report["verified"] is False
    assert report["checks"]["cold_parent_minimum"] is False
    assert report["checks"]["paired_switch_timing"] is True
    assert report["paired_switch_timing"]["cold_restart_s"] == ARM_STARTUP_S["cold-candidate"]

    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-cuda-1138-v1")
    rows = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    for row in rows:
        assert row["paired_switch_timing"] == report["paired_switch_timing"], row["id"]
def test_audit_rejects_a_drain_window_whose_duration_overflows(tmp_path: Path):
    """Finite marks do not make a finite interval: the subtraction can overflow.

    ``-1e308`` and ``1e308`` are each finite and correctly ordered, but their
    difference overflows to ``inf`` and ``inf > 0`` reads as a positive interval.
    A corrupted archive must not be able to write ``inf`` into the artefact and
    record ``paired_switch_timing`` as passing, so the derived total and both
    halves are refused together and the hot arm carries the failure.
    """
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    window = doc["inflight_drain"]["drain_window"]
    window["started_monotonic"] = -1e308
    window["leases_drained_monotonic"] = 0.0
    window["settled_monotonic"] = 1e308
    hot_path.write_text(json.dumps(doc), encoding="utf-8")

    report = _audit(tmp_path, media_map)
    assert report["verified"] is False
    assert report["checks"]["paired_switch_timing"] is False
    timing = report["paired_switch_timing"]
    assert timing["hot_switch_s"] is None
    assert timing["hot_drain_wait_s"] is None
    assert timing["hot_settle_s"] is None
    # The cold side is still measured, so the refusal is the hot side alone.
    assert timing["cold_restart_s"] == ARM_STARTUP_S["cold-candidate"]
    assert any(
        "paired_switch_timing" in failure and "drain_window" in failure
        for failure in report["failures"]
    )

    out = tmp_path / "replay" / "results"
    write_replay_results(tmp_path, report, out, "box-vllm-omni-910b1-937-v1")
    rows = {r["id"]: r for r in map(json.loads, (out / "trials.jsonl").read_text().splitlines())}
    assert rows["hot"]["status"] == "fail"
    assert "paired_switch_timing" in rows["hot"]["conclusion"]


@pytest.mark.parametrize("malformed", ["inflight_drain", "drain_window"])
def test_a_malformed_timing_structure_still_reports_the_cold_parent_floor(
    tmp_path: Path, malformed: str
):
    """A timing structure that is not an object must not lose the floor refusal.

    The timing is derived before the cold-parent gates, so an old archive whose
    ``inflight_drain`` or ``drain_window`` is not an object used to raise at the
    ``.get()`` and no report came out at all: the bundle that must be refused on
    its cold-parent count produced nothing. The malformed structure is now a
    refusal on the hot arm with every duration left empty, and the floor refusal
    is written next to it.
    """
    media_map = _write_bundle(tmp_path)
    hot_path = tmp_path / "hot" / "evidence.json"
    doc = json.loads(hot_path.read_text(encoding="utf-8"))
    if malformed == "inflight_drain":
        doc["inflight_drain"] = "corrupted"
    else:
        doc["inflight_drain"]["drain_window"] = ["corrupted"]
    hot_path.write_text(json.dumps(doc), encoding="utf-8")

    report = audit_pilot_bundle(
        tmp_path, decoder=lambda p: media_map[Path(p)], min_cold_parents=4
    )
    assert report["verified"] is False
    # Both reasons reach the report: the floor and the malformed timing structure.
    assert report["checks"]["cold_parent_minimum"] is False
    assert report["checks"]["paired_switch_timing"] is False
    assert any(
        "carries 2 cold-parent" in failure and "requires at least 4" in failure
        for failure in report["failures"]
    )
    assert any(
        "paired_switch_timing" in failure and "drain_window" in failure
        for failure in report["failures"]
    )
    # The hot arm carries the timing refusal, and no duration is read from it.
    assert report["arm_checks"]["hot"]["paired_switch_timing"] is False
    assert any(
        "paired_switch_timing" in failure for failure in report["arm_failures"]["hot"]
    )
    timing = report["paired_switch_timing"]
    assert timing["hot_switch_s"] is None
    assert timing["hot_drain_wait_s"] is None
    assert timing["hot_settle_s"] is None
    assert "cold_over_hot_ratio" not in timing
    # The cold side is still measured, so the refusal is the hot side alone.
    assert timing["cold_restart_s"] == ARM_STARTUP_S["cold-candidate"]
    # No rule is frozen from a bundle refused on its cold parents.
    assert report["parity_rule"] == {}

