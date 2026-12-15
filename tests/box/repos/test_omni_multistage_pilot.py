"""CPU tests for the #1140 PR-3 multi-stage pilot runner and offline auditor."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import CodeType

import pytest

from tests.box.vllm_omni.media_parity import DecodedMedia

sys.path.insert(0, str(Path(__file__).resolve().parent / "vllm_omni"))
import run_omni_multistage_pilot as pilot  # noqa: E402
from audit_multistage_pilot import audit_multistage_bundle  # noqa: E402

PARENT_SOURCE = (
    "def minimax_h3_rf_v_to_x0(xt, sigma_t, v):\n    x0 = xt + sigma_t * v\n    return x0\n"
)
DIT_MODULE = pilot.DIT_MODULE
DIT_FUNC = pilot.DIT_FUNC
AR_MODULE = "vllm_omni.model_executor.models.minimax_h3.encoder"
AR_FUNC = "encode_step"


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


def _enrolment() -> dict:
    return {
        "pipeline": "minimax_h3_disaggregated",
        "connector_kind": "SharedMemoryConnector",
        "stages": [
            {
                "stage_id": 0,
                "model_role": "ar_encoder",
                "num_ranks": 1,
                "has_kv_cache": True,
            },
            {
                "stage_id": 1,
                "model_role": "dit_diffusion",
                "num_ranks": 1,
                "has_kv_cache": False,
            },
        ],
    }


def _residency(pid: int = 4242, instance: str = "ar-inst", storage: str = "wt") -> dict:
    return {
        "stage0:ar_encoder:rank0": {
            "stage_id": 0,
            "model_role": "ar_encoder",
            "rank": 0,
            "pid": pid,
            "model_instance_id": instance,
            "weight_storage_id": storage,
        },
        "stage1:dit_diffusion:rank0": {
            "stage_id": 1,
            "model_role": "dit_diffusion",
            "rank": 0,
            "pid": pid + 1,
            "model_instance_id": "dit-inst",
            "weight_storage_id": "wt-dit",
        },
    }


def _write_media(root: Path, arm: str, name: str, payload: bytes) -> tuple[str, str]:
    directory = root / arm
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(payload)
    return str(path), hashlib.sha256(payload).hexdigest()


def _check_receipt(
    *,
    module: str,
    target: str,
    stage_id: int,
    model_role: str,
    output_sha: str,
    request_id: str = "video_sync-0123456789abcdef",
    calls: int = 8,
) -> dict:
    return {
        "code": "ok",
        "phase": "observed",
        "details": {
            "request_id": request_id,
            "completed": True,
            "output": {"request_id": request_id, "sha256": output_sha, "status": 200},
            "witnesses": {
                f"stage{stage_id}:{model_role}:worker:{module}:{target}": {
                    "binding_id": "bind",
                    "code_hash": "a" * 64,
                    "verified_aliases": 0,
                    "calls": calls,
                    "hit": calls > 0,
                }
            },
        },
    }


def _stage_entry(
    root: Path,
    *,
    stage_id: int,
    model_role: str,
    module: str,
    target: str,
    residency_after_install: dict,
    residency_after_uninstall: dict,
    witness_output_sha: str | None = None,
) -> dict:
    visible_path, visible_sha = _write_media(root, "hot", f"hot_{model_role}.mp4", b"visible")
    restored_path, restored_sha = _write_media(
        root, "hot", f"hot_{model_role}_restored.mp4", b"parent"
    )
    return {
        "stage_id": stage_id,
        "model_role": model_role,
        "module": module,
        "target": f"{module}:{target}",
        "install": {"code": "ok", "details": {"stages": [[stage_id, model_role]]}},
        "uninstall": {"code": "ok", "details": {"removed_patch_ids": [f"p-{model_role}"]}},
        "video": {
            "receipt": _check_receipt(
                module=module,
                target=target,
                stage_id=stage_id,
                model_role=model_role,
                output_sha=witness_output_sha or visible_sha,
            ),
            "mp4_path": visible_path,
            "mp4_sha256": visible_sha,
        },
        "restored": {
            "receipt": _check_receipt(
                module=module,
                target=target,
                stage_id=stage_id,
                model_role=model_role,
                output_sha=restored_sha,
            ),
            "mp4_path": restored_path,
            "mp4_sha256": restored_sha,
        },
        "residency_after_install": residency_after_install,
        "residency_after_uninstall": residency_after_uninstall,
    }


def _build_bundle(root: Path) -> dict:
    request_fields = {"prompt": "frozen", "seed": 1101}
    docs: dict[str, dict] = {}
    for index, arm in enumerate(("cold-parent-1", "cold-parent-2")):
        path, digest = _write_media(root, arm, f"{arm}.mp4", b"parent")
        docs[arm] = {
            "arm": arm,
            "enrolment": _enrolment(),
            "request_fields": request_fields,
            "startup": {"worker": {"identity": {"instance_id": f"inst-{index}"}}},
            "check": {"receipt": {}, "mp4_path": path, "mp4_sha256": digest},
            "cleanup_ok": True,
            "cleanup_proof": {"domain_empty": True},
        }
    path, digest = _write_media(root, "cold-candidate", "cold-candidate.mp4", b"visible")
    docs["cold-candidate"] = {
        "arm": "cold-candidate",
        "enrolment": _enrolment(),
        "request_fields": request_fields,
        "startup": {"worker": {"identity": {"instance_id": "inst-cand"}}},
        "check": {"receipt": {}, "mp4_path": path, "mp4_sha256": digest},
        "cleanup_ok": True,
        "cleanup_proof": {"domain_empty": True},
    }

    base_path, base_sha = _write_media(root, "hot", "hot_parent.mp4", b"parent")
    baseline = _residency()
    docs["hot"] = {
        "arm": "hot",
        "enrolment": _enrolment(),
        "request_fields": request_fields,
        "startup": {"worker": {"identity": {"instance_id": "inst-hot"}}},
        "base": {"receipt": {}, "mp4_path": base_path, "mp4_sha256": base_sha},
        "residency_before": baseline,
        "per_stage": {
            "stage1:dit_diffusion": _stage_entry(
                root,
                stage_id=1,
                model_role="dit_diffusion",
                module=DIT_MODULE,
                target=DIT_FUNC,
                residency_after_install=baseline,
                residency_after_uninstall=baseline,
            ),
            "stage0:ar_encoder": _stage_entry(
                root,
                stage_id=0,
                model_role="ar_encoder",
                module=AR_MODULE,
                target=AR_FUNC,
                residency_after_install=baseline,
                residency_after_uninstall=baseline,
            ),
        },
        "wrong_stage_refusal": {
            "code": "invalid_request",
            "details": {"reason": "unknown multi-stage participant (7, 'ghost_stage')"},
        },
        "stale_chunk_control": {
            "connector_id": "shm_stage0_to_stage1",
            "transfer_id": "shm_stage0_to_stage1:0:1",
            "chunk_generation": 0,
            "active_generation": 1,
            "refusal": {
                "code": "in_doubt",
                "reason": "stale_generation: delayed connector chunk from generation 0",
            },
            "pipeline_isolated": True,
        },
        "cleanup_ok": True,
        "cleanup_proof": {"domain_empty": True},
    }
    for arm, doc in docs.items():
        (root / arm / "evidence.json").write_text(
            json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8"
        )
    return docs


def _decoder(label_to_media: dict[str, DecodedMedia]):
    def decode(path):
        return label_to_media[Path(path).read_bytes()]

    return decode


def _media_map() -> dict[bytes, DecodedMedia]:
    return {
        b"parent": _media(10, 0.5),
        b"visible": _media(200, 0.9),
    }


def test_multistage_audit_accepts_a_complete_bundle(tmp_path):
    _build_bundle(tmp_path)
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is True, report["failures"]
    assert report["checks"]["install_uninstall_each_stage_role"] is True
    assert report["checks"]["unmodified_stage_residency"] is True
    assert report["checks"]["wrong_stage_refused"] is True
    assert report["checks"]["stale_chunk_refused"] is True
    assert report["checks"]["cleanup_proof"] is True


def test_multistage_audit_refuses_a_missing_arm(tmp_path):
    _build_bundle(tmp_path)
    (tmp_path / "hot" / "evidence.json").unlink()
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert "hot" in report["missing_arms"]


def _rewrite_hot(root: Path, doc: dict) -> None:
    (root / "hot" / "evidence.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8"
    )


def _hot_snapshots(doc: dict) -> list[dict]:
    """Every distinct residency snapshot the hot arm carries, baseline included.

    The fixture hands the same baseline dict to every snapshot, so identity
    dedupes what would otherwise be five views of one object.
    """
    candidates = [doc["residency_before"]]
    for stage in doc["per_stage"].values():
        candidates += [stage["residency_after_install"], stage["residency_after_uninstall"]]
    snapshots: list[dict] = []
    for snapshot in candidates:
        if all(snapshot is not seen for seen in snapshots):
            snapshots.append(snapshot)
    return snapshots


def test_multistage_audit_refuses_an_accepted_wrong_stage_patch(tmp_path):
    docs = _build_bundle(tmp_path)
    docs["hot"]["wrong_stage_refusal"] = {"code": "ok"}
    _rewrite_hot(tmp_path, docs["hot"])
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["wrong_stage_refused"] is False


def test_multistage_audit_refuses_a_missing_wrong_stage_refusal(tmp_path):
    """An export that never recorded the wrong-stage probe is not a refusal."""
    docs = _build_bundle(tmp_path)
    del docs["hot"]["wrong_stage_refusal"]
    _rewrite_hot(tmp_path, docs["hot"])
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["wrong_stage_refused"] is False
    assert any("wrong-stage refusal credential" in failure for failure in report["failures"])


def test_multistage_audit_refuses_an_unrelated_wrong_stage_error_code(tmp_path):
    """Only an ``invalid_request`` from the wrong-stage probe is a refusal."""
    docs = _build_bundle(tmp_path)
    docs["hot"]["wrong_stage_refusal"] = {
        "code": "in_doubt",
        "details": {"reason": "the coordinator lost the participant"},
    }
    _rewrite_hot(tmp_path, docs["hot"])
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["wrong_stage_refused"] is False


def test_multistage_audit_refuses_a_wrong_stage_refusal_for_another_reason(tmp_path):
    docs = _build_bundle(tmp_path)
    docs["hot"]["wrong_stage_refusal"] = {
        "code": "invalid_request",
        "details": {"reason": "unsupported multi-stage operation install"},
    }
    _rewrite_hot(tmp_path, docs["hot"])
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["wrong_stage_refused"] is False


def test_multistage_audit_refuses_a_wrong_stage_refusal_naming_an_enrolled_stage(tmp_path):
    docs = _build_bundle(tmp_path)
    docs["hot"]["wrong_stage_refusal"] = {
        "code": "invalid_request",
        "details": {"reason": "unknown multi-stage participant (0, 'ar_encoder')"},
    }
    _rewrite_hot(tmp_path, docs["hot"])
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["wrong_stage_refused"] is False


def test_multistage_audit_refuses_an_unrefused_stale_chunk(tmp_path):
    docs = _build_bundle(tmp_path)
    docs["hot"]["stale_chunk_control"]["refusal"] = None
    (tmp_path / "hot" / "evidence.json").write_text(
        json.dumps(docs["hot"], indent=2, sort_keys=True), encoding="utf-8"
    )
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["stale_chunk_refused"] is False


def test_multistage_audit_refuses_untouched_stage_residency_drift(tmp_path):
    docs = _build_bundle(tmp_path)
    drifted = _residency(instance="ar-inst-reloaded")
    docs["hot"]["per_stage"]["stage1:dit_diffusion"]["residency_after_install"] = drifted
    _rewrite_hot(tmp_path, docs["hot"])
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["unmodified_stage_residency"] is False


def test_multistage_audit_refuses_a_missing_residency_record(tmp_path):
    """A hot arm with no residency record cannot prove the untouched stage stayed."""
    docs = _build_bundle(tmp_path)
    del docs["hot"]["residency_before"]
    _rewrite_hot(tmp_path, docs["hot"])
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["unmodified_stage_residency"] is False
    assert any("residency_before" in failure for failure in report["failures"])


def test_multistage_audit_refuses_a_malformed_residency_baseline(tmp_path):
    """A baseline entry that is not a record must be reported, not raised."""
    docs = _build_bundle(tmp_path)
    # The fixture hands the same mapping to residency_before and to both after-snapshots,
    # so a separate copy is needed to leave the comparisons well-formed.
    docs["hot"]["residency_before"] = {
        key: value for key, value in docs["hot"]["residency_before"].items()
    }
    docs["hot"]["residency_before"]["stage0:ar_encoder:rank0"] = "not-a-record"
    _rewrite_hot(tmp_path, docs["hot"])
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["unmodified_stage_residency"] is False
    assert any("is not a record" in failure for failure in report["failures"])


def test_multistage_audit_refuses_an_export_that_drops_an_untouched_rank(tmp_path):
    """The ranks to verify come from the enrolment, not from the snapshot under audit."""
    docs = _build_bundle(tmp_path)
    for snapshot in _hot_snapshots(docs["hot"]):
        snapshot.pop("stage0:ar_encoder:rank0")
    _rewrite_hot(tmp_path, docs["hot"])
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["unmodified_stage_residency"] is False


def test_multistage_audit_refuses_snapshots_that_omit_the_same_residency_field(tmp_path):
    """Two snapshots that both omit a field are not evidence of an unchanged field."""
    docs = _build_bundle(tmp_path)
    for snapshot in _hot_snapshots(docs["hot"]):
        snapshot["stage0:ar_encoder:rank0"].pop("weight_storage_id")
    _rewrite_hot(tmp_path, docs["hot"])
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["unmodified_stage_residency"] is False


def test_multistage_audit_refuses_a_witness_bound_to_another_artefact(tmp_path):
    docs = _build_bundle(tmp_path)
    docs["hot"]["per_stage"]["stage1:dit_diffusion"]["video"]["receipt"]["details"]["output"][
        "sha256"
    ] = "f" * 64
    (tmp_path / "hot" / "evidence.json").write_text(
        json.dumps(docs["hot"], indent=2, sort_keys=True), encoding="utf-8"
    )
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["install_uninstall_each_stage_role"] is False


def test_multistage_audit_refuses_an_arm_that_skips_an_enrolled_stage(tmp_path):
    docs = _build_bundle(tmp_path)
    del docs["hot"]["per_stage"]["stage0:ar_encoder"]
    (tmp_path / "hot" / "evidence.json").write_text(
        json.dumps(docs["hot"], indent=2, sort_keys=True), encoding="utf-8"
    )
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["install_uninstall_each_stage_role"] is False


def test_multistage_audit_refuses_a_cleanup_that_was_not_proven_empty(tmp_path):
    docs = _build_bundle(tmp_path)
    docs["hot"]["cleanup_proof"] = {"domain_empty": False}
    (tmp_path / "hot" / "evidence.json").write_text(
        json.dumps(docs["hot"], indent=2, sort_keys=True), encoding="utf-8"
    )
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["cleanup_proof"] is False


def test_multistage_audit_refuses_arms_on_different_enrolments(tmp_path):
    docs = _build_bundle(tmp_path)
    docs["hot"]["enrolment"]["stages"][0]["model_role"] = "other_role"
    (tmp_path / "hot" / "evidence.json").write_text(
        json.dumps(docs["hot"], indent=2, sort_keys=True), encoding="utf-8"
    )
    report = audit_multistage_bundle(tmp_path, decoder=_decoder(_media_map()))
    assert report["verified"] is False
    assert report["checks"]["one_frozen_enrolment"] is False


# --- runner helpers --------------------------------------------------------------------


def test_multistage_runner_accepts_cold_parent_arms_and_fixed_arms():
    assert pilot._arm_name("cold-parent-1") == "cold-parent-1"
    assert pilot._arm_name("cold-parent-9") == "cold-parent-9"
    assert pilot._arm_name("hot") == "hot"
    with pytest.raises(Exception):
        pilot._arm_name("cold-parent-0")


def test_multistage_runner_builds_one_enrolled_config_per_stage():
    configs = pilot._build_stage_configs(
        "/models/MiniMax-H3",
        ar_module=AR_MODULE,
        ar_target=f"{AR_MODULE}:{AR_FUNC}",
        dit_module=DIT_MODULE,
        dit_target=f"{DIT_MODULE}:{DIT_FUNC}",
        encoder_ranks=2,
        dit_ranks=4,
        env={"HF_HUB_OFFLINE": "1"},
        request_fields={"prompt": "frozen"},
    )
    assert set(configs) == {0, 1}
    assert configs[0].stage_kind == "ar_encoder"
    assert configs[1].stage_kind == "dit_diffusion"
    assert configs[0].effective_engine_args("npu")["worker_extension_cls"].endswith(
        "AscendArStageWorkerExtension"
    )
    assert configs[1].effective_engine_args("npu")["worker_extension_cls"].endswith(
        "AscendDiffusionWorkerExtension"
    )
    assert configs[0].effective_engine_args("npu")["num_gpus"] == 2
    assert configs[1].effective_engine_args("npu")["num_gpus"] == 4


def test_multistage_runner_visible_source_mount_restores_the_parent(tmp_path, monkeypatch):
    module = tmp_path / "scheduling_minimax_h3_euler_ancestral.py"
    module.write_text(PARENT_SOURCE, encoding="utf-8")
    monkeypatch.setattr(pilot, "_resolve_module_file", lambda name: module)

    with pilot._visible_source_mount(True) as record:
        assert pilot.VISIBLE_PERTURBATION in module.read_text(encoding="utf-8")
        assert record["visible_source_mounted"] is True

    assert module.read_text(encoding="utf-8") == PARENT_SOURCE
    assert record["restore_verified"] is True
    assert not Path(record["backup_path"]).exists()


def test_multistage_runner_refuses_a_leftover_parent_backup(tmp_path, monkeypatch):
    module = tmp_path / "scheduling_minimax_h3_euler_ancestral.py"
    module.write_text(PARENT_SOURCE, encoding="utf-8")
    module.with_name(module.name + ".inferrsi-parent-backup").write_text("stale", encoding="utf-8")
    monkeypatch.setattr(pilot, "_resolve_module_file", lambda name: module)
    with pytest.raises(RuntimeError, match="leftover parent backup"):
        with pilot._visible_source_mount(True):
            pass


# --- AR stage visible perturbation -----------------------------------------------------

AR_PARENT_SOURCE = '''
from typing import NamedTuple


class OmniOutput(NamedTuple):
    text_hidden_states: object
    multimodal_outputs: object = None
    intermediate_tensors: object = None
    next_token_id: object = None


class Backbone:
    def make_omni_output(self, model_outputs, **kwargs):
        return OmniOutput(
            text_hidden_states=model_outputs,
            multimodal_outputs={"hidden_states": {"output": model_outputs}},
        )


class MiniMaxH3Encoder(Backbone):
    def make_omni_output(self, model_outputs, **kwargs):
        output = super().make_omni_output(model_outputs, **kwargs)
        return output
'''

# The enrolled AR target as the module really carries it. The explicit-target
# admission rule depends on the AST nodes the new body adds, so it is checked
# against this shape rather than against a simplified stand-in.
AR_REAL_TARGET_SOURCE = '''
from __future__ import annotations


class MiniMaxH3Encoder:
    def make_omni_output(
        self,
        model_outputs: torch.Tensor | OmniOutput,
        **kwargs: Any,
    ) -> OmniOutput:
        output = super().make_omni_output(model_outputs, **kwargs)
        infos = kwargs.get("model_intermediate_buffer") or []
        if not isinstance(infos, Sequence) or not infos:
            return output
        sample_eligible = kwargs.get("request_sample_eligible")
        if sample_eligible is None:
            sample_eligible = [True] * len(infos)
        if len(sample_eligible) != len(infos):
            raise RuntimeError(
                f"MiniMax H3 unified encoder received {len(sample_eligible)} sampling flags "
                f"for {len(infos)} requests"
            )
        per_request: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
        release_workspace = False
        for eligible, info in zip(sample_eligible, infos, strict=True):
            if not eligible:
                per_request.append(None)
                continue
            if not isinstance(info, dict) or not self._has_encoder_input(info):
                raise RuntimeError(
                    "MiniMax H3 unified encoder request metadata is missing from the runner"
                )
            release_workspace = True
            if _MEDIA_CONDITIONING_CACHE_KEY not in info:
                info[_MEDIA_CONDITIONING_CACHE_KEY] = self._encode_media(self._media_input(info))
            if not self._component_leader:
                continue
            cached = info.get(_MEDIA_CONDITIONING_CACHE_KEY)
            if not isinstance(cached, MiniMaxH3EncoderMediaConditioning):
                raise RuntimeError("MiniMax H3 encoder components did not produce conditioning")
            per_request.append(cached.to_omni_components())

        if release_workspace:
            torch.accelerator.empty_cache()
        if not self._component_leader:
            return output

        if not any(item is not None for item in per_request):
            return output
        empty = torch.empty((0,), dtype=torch.float32)
        multimodal_outputs = dict(output.multimodal_outputs or {})
        dotted_key = f"kv_metadata.{MINIMAX_H3_ENCODER_LAYOUT_KEY}"
        multimodal_outputs[dotted_key] = [
            item[2] if item is not None else torch.empty((0,), dtype=torch.int64)
            for item in per_request
        ]

        embed = dict(multimodal_outputs.get("embed") or {})
        embed["embedding"] = [item[0] if item is not None else empty for item in per_request]
        embed["speech_feat"] = [item[1] if item is not None else empty for item in per_request]
        multimodal_outputs["embed"] = embed
        return OmniOutput(
            text_hidden_states=output.text_hidden_states,
            multimodal_outputs=multimodal_outputs,
            intermediate_tensors=output.intermediate_tensors,
            next_token_id=output.next_token_id,
        )
'''


class _Conditioning:
    def __init__(self, value):
        self.value = value

    def __mul__(self, other):
        return _Conditioning(self.value * other)


def _target_function(source: str) -> ast.FunctionDef:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == "make_omni_output":
            return node
    raise AssertionError("make_omni_output is not defined in the source")


def _target_code(source: str) -> CodeType:
    module = compile(source, "encoder.py", "exec")
    for const in module.co_consts:
        if isinstance(const, CodeType) and const.co_name == "MiniMaxH3Encoder":
            for item in const.co_consts:
                if isinstance(item, CodeType) and item.co_name == "make_omni_output":
                    return item
    raise AssertionError("make_omni_output has no compiled code object")


def test_multistage_runner_ar_visible_source_scales_the_emitted_text_conditioning():
    candidate = pilot._make_ar_visible_source(AR_PARENT_SOURCE)
    assert candidate != AR_PARENT_SOURCE
    # The swap compiles the candidate module, so it must stay valid Python.
    compile(candidate, "encoder.py", "exec")
    # The perturbation is confined to the one enrolled target.
    assert candidate.count("output[0] * 1.15") == 1

    namespace: dict = {}
    exec(compile(candidate, "encoder.py", "exec"), namespace)
    emitted = namespace["MiniMaxH3Encoder"]().make_omni_output(_Conditioning(2.0))
    assert emitted.text_hidden_states.value == 2.0 * 1.15
    assert emitted.multimodal_outputs["hidden_states"]["output"].value == 2.0 * 1.15
    assert emitted.intermediate_tensors is None
    assert emitted.next_token_id is None


def test_ar_visible_source_stays_inside_the_explicit_target_body_admission():
    """The Box kernel admits only compatible function-body changes for explicit targets.

    A body that reaches for an attribute or stores through a subscript is refused with
    ``explicit targets accept only compatible function-body changes``, so the
    perturbation has to add none of those nodes.
    """
    from inferrsi.box.kernel import swap, syntax

    candidate = pilot._make_ar_visible_source(AR_REAL_TARGET_SOURCE)
    before, after = _target_function(AR_REAL_TARGET_SOURCE), _target_function(candidate)

    assert syntax.legacy_body_changes(before, after) == {}
    assert syntax.docstring(before.body) == syntax.docstring(after.body)
    assert syntax.shape(before.args) == syntax.shape(after.args)
    assert syntax.shape(before.returns) == syntax.shape(after.returns)

    before_code, after_code = _target_code(AR_REAL_TARGET_SOURCE), _target_code(candidate)
    assert after_code.co_flags == before_code.co_flags
    assert after_code.co_freevars == before_code.co_freevars
    assert swap._global_writes(after_code) - swap._global_writes(before_code) == {}
    # A global the parent body never referenced has no recorded binding, and an
    # unbound global is one of the forbidden ones.
    assert swap._globals(after_code) <= swap._globals(before_code)

    # The negative control: an attribute access is exactly what the rule refuses.
    refused = AR_REAL_TARGET_SOURCE.replace(
        pilot.AR_ANCHOR,
        pilot.AR_ANCHOR + "        scaled = output.text_hidden_states * 1.15\n",
        1,
    )
    assert syntax.legacy_body_changes(before, _target_function(refused))


def test_multistage_runner_refuses_an_ar_source_without_the_anchor():
    with pytest.raises(RuntimeError, match="not found"):
        pilot._make_ar_visible_source("def other():\n    return None\n")
