"""Unit tests for the #937 Ascend 910B1 vLLM-Omni pilot offline receipt auditor."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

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
    rank: int = 0,
    pid: int = 201,
    activation: str,
    generation: int,
    instance_id: str = "inst-hot",
    request_id: str,
    output_request_id: str,
    output_sha: str,
) -> dict:
    return {
        "code": "ok",
        "operation": "check",
        "identity": {
            "activation_id": activation,
            "generation": generation,
            "instance_id": instance_id,
        },
        "details": {
            "stage_id": stage,
            "request_id": request_id,
            "output": {"sha256": output_sha, "request_id": output_request_id},
            "participants": {
                f"stage{stage}/rank{rank}": {
                    "activation_id": activation,
                    "operation_id": request_id,
                    "stage_id": stage,
                    "rank": rank,
                    "pid": pid,
                    "witnesses": {TARGET: calls, ZERO: zero_calls},
                }
            },
            "witnesses": {
                TARGET: {
                    "hit": calls > 0,
                    "calls": calls,
                    "stage_id": stage,
                    "rank": rank,
                    "pid": pid,
                },
                ZERO: {
                    "hit": zero_calls > 0,
                    "calls": zero_calls,
                    "stage_id": stage,
                    "rank": rank,
                    "pid": pid,
                },
            },
        },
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


def _startup(pid: int) -> dict:
    return {
        "stage_id": 0,
        "worker": {
            "stage_id": 0,
            "rank": 0,
            "pid": pid,
            "enforce_eager": True,
            "diffusion_use_graph": False,
        },
    }


def _write_bundle(root: Path) -> dict[Path, DecodedMedia]:
    parent_media = _media(20, 0.25)
    cand_media = _media(90, 0.75)
    media_map: dict[Path, DecodedMedia] = {}
    clock = {
        "hostname": "npu-host",
        "kernel_boot_id": "boot-123",
        "clock_source": "CLOCK_MONOTONIC",
    }

    def _put(arm: str, filename: str, media: DecodedMedia) -> tuple[str, str]:
        path = root / arm / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"{arm}/{filename}".encode()
        path.write_bytes(payload)
        media_map[path] = media
        return str(path), hashlib.sha256(payload).hexdigest()

    def _arm_doc(arm: str, media: DecodedMedia, *, code_hash: str, pid: int) -> dict:
        path, sha = _put(arm, f"{arm}.mp4", media)
        return {
            "arm": arm,
            "target": TARGET,
            "zero_target": ZERO,
            "host_clock": clock,
            "startup": _startup(pid),
            "code_hash": code_hash,
            "check_receipt": _check_receipt(
                activation=f"act-{arm}",
                generation=0,
                instance_id=f"inst-{arm}",
                request_id=f"req-{arm}",
                output_request_id=_output_request_id(arm),
                output_sha=sha,
                pid=pid,
            ),
            "mp4_path": path,
            "mp4_sha256": sha,
            "cleanup_ok": True,
            "cleanup_proof": {"domain_empty": True},
        }

    for arm in ("cold-parent-1", "cold-parent-2"):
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
            ),
            "mp4_path": path,
            "mp4_sha256": sha,
        }

    hot_doc = {
        "arm": "hot",
        "target": TARGET,
        "zero_target": ZERO,
        "host_clock": clock,
        "startup": _startup(201),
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
    }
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
            {
                "arm": "graph-refusal",
                "refused_code": "restart_required",
                "cleanup_proof": {"domain_empty": True},
            }
        ),
        encoding="utf-8",
    )

    (root / "fault-isolation").mkdir(parents=True, exist_ok=True)
    (root / "fault-isolation" / "evidence.json").write_text(
        json.dumps(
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

