"""Ascend 910B1 multi-stage pilot runner for #1140 PR-3 (MiniMax-H3 AR/Encoder -> DiT).

Executes the device arms the PR-3 acceptance names against the frozen
``minimax_h3_disaggregated`` two-stage pipeline:

- ``cold-parent-N``: independent cold launch of the two-stage pipeline. Every arm
  records the enrolment it actually booted with and the final video digest.
- ``cold-candidate``: independent cold launch with the visible perturbation source
  mounted over the registered DiT target module on disk.
- ``hot``: parent baseline, then install -> check -> uninstall on **each** enrolled
  stage role, the untouched stage's residency read from its own live objects
  before install, after install and after uninstall, a wrong-stage refusal
  control, and a delayed cross-generation connector chunk delivered against the
  real inter-stage connector.

The AR/encoder target is not guessed: ``--ar-module`` and ``--ar-target`` must
name a module and synchronous target that the enrolled stage really registers, and
the arm fails closed when it does not.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Any

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_omni import (
    MultiStageOmniLab,
    VllmOmniConfig,
    minimax_h3_disaggregated_profile,
)
from inferrsi.harness.executor.local_process import supervised_service
from tests.box.vllm_omni.media_parity import decode_mp4_with_pyav

DIT_MODULE = "vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral"
DIT_FUNC = "minimax_h3_rf_v_to_x0"
VISIBLE_PERTURBATION = "x0 = xt + sigma_t * v * 1.15"
AR_ANCHOR = "        output = super().make_omni_output(model_outputs, **kwargs)\n"
# An explicit-target edit may only change a target's body, and the Box kernel admits
# only "compatible function-body changes": the new body may not add an attribute
# access, a subscript store, an import, a global/nonlocal or a legacy mutator call.
# The perturbation therefore rebuilds the NamedTuple positionally (``output[0]`` is a
# load) and copies the conditioning dict with a dict display (``{**x, "k": v}``)
# instead of assigning through a subscript. It adds no constrained node at all.
AR_VISIBLE_PERTURBATION = """        output = OmniOutput(
            output[0] * 1.15,
            {
                **output[1],
                "hidden_states": {
                    **output[1]["hidden_states"],
                    "output": output[1]["hidden_states"]["output"] * 1.15,
                },
            },
            output[2],
            output[3],
        )
"""
_COLD_PARENT_ARM = re.compile(r"cold-parent-([1-9][0-9]*)")
FIXED_ARMS = ("cold-candidate", "hot")

DEFAULT_REQUEST: dict[str, Any] = {
    "prompt": (
        "In a snowy blue-purple forest, Ori carefully walks past a sleeping giant; "
        "footsteps crunch in the snow while the creature breathes and softly snorts."
    ),
    "width": 672,
    "height": 384,
    "aspect_ratio": "16:9",
    "fps": 24,
    "num_inference_steps": 4,
    "flow_shift": 12.0,
    "audio_flow_shift": 3.0,
    "seed": 1101,
    "extra_params": {"task": "t2va", "duration": 4.0},
}


def _arm_name(value: str) -> str:
    if value in FIXED_ARMS or _COLD_PARENT_ARM.fullmatch(value):
        return value
    raise argparse.ArgumentTypeError(
        f"unknown arm {value!r}: expected cold-parent-N (N >= 1) or one of "
        + ", ".join(FIXED_ARMS)
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_visible_source(parent_source: str) -> str:
    needle = "x0 = xt + sigma_t * v"
    if needle not in parent_source:
        raise RuntimeError(f"Expected anchor {needle!r} not found")
    return parent_source.replace(needle, VISIBLE_PERTURBATION, 1)


def _make_ar_visible_source(parent_source: str) -> str:
    """Scale the text conditioning the AR stage emits, the way the DiT arm scales ``x0``.

    ``MiniMaxH3Encoder.make_omni_output`` is the only symbol the AR stage enrols, and
    it is the only place the stage turns the encoder's hidden states into the payload
    the diffusion stage consumes. ``OmniOutput`` carries the same tensor twice, once
    as ``text_hidden_states`` and once under ``multimodal_outputs["hidden_states"]
    ["output"]``, so both copies are scaled; the DiT stage reads that tensor as its
    text conditioning and the emitted video changes.

    The rebuild is positional and copies the conditioning dict with a dict display
    because an explicit-target edit may not add an attribute access or a subscript
    store; see :data:`AR_VISIBLE_PERTURBATION`.
    """
    if AR_ANCHOR not in parent_source:
        raise RuntimeError(f"Expected anchor {AR_ANCHOR!r} not found")
    return parent_source.replace(AR_ANCHOR, AR_ANCHOR + AR_VISIBLE_PERTURBATION, 1)


def _make_noop_source(parent_source: str) -> str:
    needle = "x0 = xt + sigma_t * v"
    replacement = "delta_v = sigma_t * v\n    x0 = xt + delta_v"
    if needle not in parent_source:
        raise RuntimeError(f"Expected anchor {needle!r} not found")
    return parent_source.replace(needle, replacement, 1)


def _resolve_module_file(module: str) -> Path:
    from importlib.util import find_spec

    spec = find_spec(module)
    origin = getattr(spec, "origin", None)
    if not origin or origin in {"built-in", "frozen"}:
        raise RuntimeError(f"module {module!r} has no on-disk source file (origin={origin!r})")
    path = Path(origin)
    if not path.is_file():
        raise RuntimeError(f"module {module!r} resolved to {path}, which is not a file")
    return path


@contextmanager
def _visible_source_mount(enabled: bool, *, module: str = DIT_MODULE):
    """Overwrite the on-disk DiT target module for one cold start and restore it after."""
    record: dict[str, Any] = {"visible_source_mounted": False, "module": module}
    if not enabled:
        yield record
        return
    path = _resolve_module_file(module)
    backup = path.with_name(path.name + ".inferrsi-parent-backup")
    if backup.exists():
        raise RuntimeError(
            f"visible-source mount refused: leftover parent backup {backup} means an earlier "
            f"mount never restored {path}"
        )
    parent_bytes = path.read_bytes()
    parent_source = parent_bytes.decode("utf-8")
    if VISIBLE_PERTURBATION in parent_source:
        raise RuntimeError(
            f"visible-source mount refused: {path} already carries the visible perturbation"
        )
    visible_bytes = _make_visible_source(parent_source).encode("utf-8")
    with backup.open("xb") as handle:
        handle.write(parent_bytes)
    record.update(
        {
            "visible_source_mounted": True,
            "module_path": str(path),
            "backup_path": str(backup),
            "parent_source": parent_source,
            "parent_sha256": _sha256_file(path),
            "mounted_sha256": None,
            "restored_sha256": None,
            "restore_verified": False,
        }
    )
    try:
        path.write_bytes(visible_bytes)
        record["mounted_sha256"] = _sha256_file(path)
        yield record
    finally:
        path.write_bytes(backup.read_bytes())
        restored = _sha256_file(path)
        if restored != record["parent_sha256"]:
            raise RuntimeError(
                f"visible-source restore failed: {path} digest {restored} != pre-mount "
                f"{record['parent_sha256']}; the parent bytes are still in {backup}"
            )
        backup.unlink()
        record.update({"restored_sha256": restored, "restore_verified": True})


def _device_snapshot(device_prefix: str = "npu") -> dict[str, Any]:
    cmd = (
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv"]
        if device_prefix == "cuda"
        else ["npu-smi", "info"]
    )
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15)
        return {"ok": True, "device_prefix": device_prefix, "lines": out.splitlines()}
    except Exception as exc:
        return {"ok": False, "device_prefix": device_prefix, "error": str(exc)}


def _make_launcher(work_dir: Path, *, drain_seconds: float | None = None):
    @contextmanager
    def launch(argv: list[str], count: int):
        env = dict(os.environ)
        with supervised_service(
            argv,
            work_dir,
            env,
            work_dir / f"owned-{count}",
            {"kind": "omni-npu-multistage-pilot"},
            drain_seconds=drain_seconds,
        ) as domain:
            process, _ = domain
            try:
                yield domain
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)

    return launch


def _build_stage_configs(
    model_path: str,
    *,
    ar_module: str,
    ar_target: str,
    dit_module: str,
    dit_target: str,
    encoder_ranks: int,
    dit_ranks: int,
    env: dict[str, str],
    request_fields: dict[str, Any],
) -> dict[int, VllmOmniConfig]:
    """Return one enrolled configuration per stage of the frozen pipeline."""

    def stage(stage_id: int, kind: str, module: str, target: str, ranks: int) -> VllmOmniConfig:
        return VllmOmniConfig(
            model=model_path,
            stage_id=stage_id,
            stage_kind=kind,
            engine_args={
                "enforce_eager": True,
                "num_gpus": ranks,
                "distributed_executor_backend": "mp",
                "trust_remote_code": True,
            },
            default_request_fields=dict(request_fields),
            allowed_modules=(module,),
            allowed_targets=(target,),
            preload_modules=(module,),
            env=env,
        )

    return {
        0: stage(0, "ar_encoder", ar_module, ar_target, encoder_ranks),
        1: stage(1, "dit_diffusion", dit_module, dit_target, dit_ranks),
    }


def _make_lab(
    stage_configs: dict[int, VllmOmniConfig],
    out_dir: Path,
    arm_name: str,
    *,
    encoder_ranks: int,
    dit_ranks: int,
    device_prefix: str,
    deploy_config: str,
    drain_seconds: float | None,
    extra_serve_args: tuple[str, ...] = (),
) -> MultiStageOmniLab:
    profile = minimax_h3_disaggregated_profile(
        encoder_ranks=encoder_ranks, dit_ranks=dit_ranks
    )
    return MultiStageOmniLab(
        stage_configs,
        f"omni-multistage-{arm_name}",
        _make_launcher(out_dir, drain_seconds=drain_seconds),
        profile=profile,
        connector_bindings={"shm_stage0_to_stage1": "SharedMemoryConnector"},
        device_prefix=device_prefix,
        serve_args=("--deploy-config", deploy_config, *extra_serve_args),
    )


def _enrolment(lab: MultiStageOmniLab) -> dict[str, Any]:
    return {
        "pipeline": lab.profile.name,
        "connector_kind": lab.profile.connector_kind,
        "stages": [
            {
                "stage_id": stage.stage_id,
                "model_role": stage.model_role,
                "num_ranks": stage.num_ranks,
                "has_kv_cache": stage.has_kv_cache,
            }
            for stage in lab.profile.stages
        ],
    }


def _residency(lab: MultiStageOmniLab) -> dict[str, Any]:
    return {
        f"stage{sid}:{role}:rank{rank}": value
        for (sid, role, rank), value in lab.residency_snapshot().items()
    }


def _patch(
    box: Box,
    patch_id: str,
    module: str,
    target: str,
    base_hash: str,
    source: str,
    *,
    stage_id: int,
    model_role: str,
) -> PatchSpec:
    identity = box.identity
    return PatchSpec(
        patch_id=patch_id,
        module=module,
        instance_id=identity.instance_id,
        generation=identity.generation,
        base_hash=base_hash,
        targets=(target,),
        source=source,
        stage_id=stage_id,
        model_role=model_role,
    )


def _run_video(
    box: Box,
    out_dir: Path,
    name: str,
    request_fields: dict[str, Any],
    targets: list[str],
) -> dict[str, Any]:
    mp4 = out_dir / f"{name}.mp4"
    receipt = box.check(
        "video_sync",
        {
            "prompt": request_fields["prompt"],
            "fields": request_fields,
            "artifact_path": str(mp4),
            "observe_targets": targets,
            "witness_policy": "all_ranks",
        },
    )
    if receipt.get("code") != "ok" or not mp4.is_file():
        raise RuntimeError(f"multi-stage video check {name} failed: {receipt}")
    return {
        "receipt": receipt,
        "mp4_path": str(mp4),
        "mp4_sha256": _sha256_file(mp4),
        "decoded_summary": decode_mp4_with_pyav(mp4).summary(),
    }


def run_cold_arm(
    model_path: str,
    out_dir: Path,
    arm_name: str,
    *,
    request_fields: dict[str, Any],
    ar_module: str,
    ar_target: str,
    dit_module: str = DIT_MODULE,
    dit_target: str = f"{DIT_MODULE}:{DIT_FUNC}",
    encoder_ranks: int = 1,
    dit_ranks: int = 1,
    device_prefix: str = "npu",
    deploy_config: str,
    timeout_s: float = 2400.0,
    drain_seconds: float | None = None,
    mount_visible_source: bool = False,
    extra_serve_args: tuple[str, ...] = (),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_OMNI_VIDEO_SYNC_TIMEOUT": "14400",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    stage_configs = _build_stage_configs(
        model_path,
        ar_module=ar_module,
        ar_target=ar_target,
        dit_module=dit_module,
        dit_target=dit_target,
        encoder_ranks=encoder_ranks,
        dit_ranks=dit_ranks,
        env=env,
        request_fields=request_fields,
    )
    lab = _make_lab(
        stage_configs,
        out_dir,
        arm_name,
        encoder_ranks=encoder_ranks,
        dit_ranks=dit_ranks,
        device_prefix=device_prefix,
        deploy_config=deploy_config,
        drain_seconds=drain_seconds,
        extra_serve_args=extra_serve_args,
    )
    mount_enabled = mount_visible_source and arm_name == "cold-candidate"
    with _visible_source_mount(mount_enabled) as mount_record:
        started = monotonic()
        box = Box(lab, timeout=timeout_s)
        startup_s = monotonic() - started
        try:
            src = box.source(dit_module, stage_id=1, model_role="dit_diffusion")
            ar_src = box.source(ar_module, stage_id=0, model_role="ar_encoder")
            if src.get("code") != "ok" or ar_src.get("code") != "ok":
                raise RuntimeError(f"{arm_name}: stage source failed: {src} / {ar_src}")
            if arm_name == "cold-candidate" and (
                VISIBLE_PERTURBATION not in src["details"]["source"]
            ):
                raise RuntimeError(
                    f"{arm_name}: registered DiT source does not carry the visible perturbation"
                )
            video = _run_video(
                box, out_dir, arm_name, request_fields, [ar_target, dit_target]
            )
            doc: dict[str, Any] = {
                "arm": arm_name,
                "device_prefix": device_prefix,
                "enrolment": _enrolment(lab),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_path": model_path,
                "targets": {0: ar_target, 1: dit_target},
                "request_fields": request_fields,
                "startup_s": round(startup_s, 3),
                "startup": lab.startup,
                "source_hash": src["details"]["source_hash"],
                "code_hash": src["details"]["bindings"][dit_target.split(":", 1)[1]]["code_hash"],
                "ar_source_hash": ar_src["details"]["source_hash"],
                "ar_code_hash": ar_src["details"]["bindings"][
                    ar_target.split(":", 1)[1]
                ]["code_hash"],
                "residency": _residency(lab),
                "check": video,
            }
        finally:
            closed = box.close()
    mount_record.pop("parent_source", None)
    doc["visible_source_mount"] = mount_record
    doc["cleanup_ok"] = closed
    doc["cleanup_proof"] = lab.cleanup_proof
    doc["device_after"] = _device_snapshot(device_prefix)
    (out_dir / "evidence.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8"
    )
    return doc


def run_hot_arm(
    model_path: str,
    out_dir: Path,
    *,
    request_fields: dict[str, Any],
    ar_module: str,
    ar_target: str,
    dit_module: str = DIT_MODULE,
    dit_target: str = f"{DIT_MODULE}:{DIT_FUNC}",
    encoder_ranks: int = 1,
    dit_ranks: int = 1,
    device_prefix: str = "npu",
    deploy_config: str,
    timeout_s: float = 2400.0,
    drain_seconds: float | None = None,
    extra_serve_args: tuple[str, ...] = (),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_OMNI_VIDEO_SYNC_TIMEOUT": "14400",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    stage_configs = _build_stage_configs(
        model_path,
        ar_module=ar_module,
        ar_target=ar_target,
        dit_module=dit_module,
        dit_target=dit_target,
        encoder_ranks=encoder_ranks,
        dit_ranks=dit_ranks,
        env=env,
        request_fields=request_fields,
    )
    lab = _make_lab(
        stage_configs,
        out_dir,
        "hot",
        encoder_ranks=encoder_ranks,
        dit_ranks=dit_ranks,
        device_prefix=device_prefix,
        deploy_config=deploy_config,
        drain_seconds=drain_seconds,
        extra_serve_args=extra_serve_args,
    )
    box = Box(lab, timeout=timeout_s)
    try:
        dit_src = box.source(dit_module, stage_id=1, model_role="dit_diffusion")
        ar_src = box.source(ar_module, stage_id=0, model_role="ar_encoder")
        if dit_src.get("code") != "ok" or ar_src.get("code") != "ok":
            raise RuntimeError(f"hot: stage source failed: {dit_src} / {ar_src}")
        dit_parent = dit_src["details"]["source"]
        ar_parent = ar_src["details"]["source"]
        dit_candidate = _make_visible_source(dit_parent)
        ar_candidate = _make_ar_visible_source(ar_parent)
        # Every check observes both enrolled targets: the Box proof rule requires a
        # witness for every known module, and each stage is armed only with the
        # targets its own enrolled configuration admits.
        observe = [ar_target, dit_target]

        base = _run_video(box, out_dir, "hot_parent", request_fields, observe)
        residency_before = _residency(lab)

        per_stage: dict[str, Any] = {}
        for stage_id, model_role, module, target, parent, candidate in (
            (1, "dit_diffusion", dit_module, dit_target, dit_parent, dit_candidate),
            (0, "ar_encoder", ar_module, ar_target, ar_parent, ar_candidate),
        ):
            key = f"stage{stage_id}:{model_role}"
            install = box.install(
                _patch(
                    box,
                    f"p-{model_role}",
                    module,
                    target.split(":", 1)[1],
                    source_hash_of(parent),
                    candidate,
                    stage_id=stage_id,
                    model_role=model_role,
                )
            )
            if install.get("code") != "ok":
                raise RuntimeError(f"{key}: install failed: {install}")
            residency_installed = _residency(lab)
            video = _run_video(box, out_dir, f"hot_{model_role}", request_fields, observe)
            uninstall = box.uninstall()
            if uninstall.get("code") != "ok":
                raise RuntimeError(f"{key}: uninstall failed: {uninstall}")
            residency_uninstalled = _residency(lab)
            restored = _run_video(
                box, out_dir, f"hot_{model_role}_restored", request_fields, observe
            )
            per_stage[key] = {
                "stage_id": stage_id,
                "model_role": model_role,
                "module": module,
                "target": target,
                "install": install,
                "video": video,
                "uninstall": uninstall,
                "restored": restored,
                "residency_after_install": residency_installed,
                "residency_after_uninstall": residency_uninstalled,
            }

        wrong_stage = box.install(
            PatchSpec(
                patch_id="p-wrong-stage",
                module=dit_module,
                instance_id=box.identity.instance_id,
                generation=box.identity.generation,
                base_hash=source_hash_of(dit_parent),
                targets=(dit_target.split(":", 1)[1],),
                source=dit_candidate,
                stage_id=7,
                model_role="ghost_stage",
            )
        )

        connector = lab.connectors["shm_stage0_to_stage1"]
        stale_chunk = connector.send({"probe": "delayed-cross-generation"})
        reset_receipt = box.reset("state")
        stale_refusal: dict[str, Any] | None = None
        try:
            lab.coordinator.deliver_connector_chunk(connector.connector_id, stale_chunk)
        except BoxError as exc:
            stale_refusal = {"code": exc.code, "reason": str(exc)}

        doc: dict[str, Any] = {
            "arm": "hot",
            "device_prefix": device_prefix,
            "enrolment": _enrolment(lab),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_path": model_path,
            "targets": {0: ar_target, 1: dit_target},
            "request_fields": request_fields,
            "startup": lab.startup,
            "base": base,
            "residency_before": residency_before,
            "per_stage": per_stage,
            "wrong_stage_refusal": wrong_stage,
            "state_reset": reset_receipt,
            "stale_chunk_control": {
                "connector_id": connector.connector_id,
                "transfer_id": stale_chunk.transfer_id,
                "chunk_generation": stale_chunk.generation,
                "active_generation": connector.generation,
                "refusal": stale_refusal,
                "pipeline_isolated": lab.coordinator.isolated,
            },
        }
    finally:
        closed = box.close()
    doc["cleanup_ok"] = closed
    doc["cleanup_proof"] = lab.cleanup_proof
    doc["device_after"] = _device_snapshot(device_prefix)
    (out_dir / "evidence.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8"
    )
    return doc


def source_hash_of(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="vLLM-Omni Box multi-stage pilot runner (Ascend NPU and CUDA GPU)"
    )
    parser.add_argument("--arm", type=_arm_name, required=True)
    parser.add_argument("--device-prefix", choices=("npu", "cuda"), default="npu")
    parser.add_argument("--model", required=True, help="Local path to the MiniMax-H3 root")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--deploy-config", required=True, help="minimax_h3_disaggregated.yaml"
    )
    parser.add_argument("--ar-module", required=True, help="AR/encoder stage target module")
    parser.add_argument("--ar-target", required=True, help="AR/encoder qualified target")
    parser.add_argument("--encoder-ranks", type=int, default=1)
    parser.add_argument("--dit-ranks", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=2400.0)
    parser.add_argument("--drain-seconds", type=float, default=None)
    parser.add_argument(
        "--serve-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="extra vllm serve argument, repeated (e.g. --init-timeout 3600)",
    )
    parser.add_argument("--mount-visible-source", action="store_true")
    args = parser.parse_args(argv)

    out = Path(args.output)
    shared: dict[str, Any] = {
        "request_fields": dict(DEFAULT_REQUEST),
        "ar_module": args.ar_module,
        "ar_target": args.ar_target,
        "encoder_ranks": args.encoder_ranks,
        "dit_ranks": args.dit_ranks,
        "device_prefix": args.device_prefix,
        "deploy_config": args.deploy_config,
        "timeout_s": args.timeout,
        "drain_seconds": args.drain_seconds,
        "extra_serve_args": tuple(args.serve_arg),
    }
    if _COLD_PARENT_ARM.fullmatch(args.arm) or args.arm == "cold-candidate":
        run_cold_arm(
            args.model,
            out,
            args.arm,
            mount_visible_source=args.mount_visible_source,
            **shared,
        )
    elif args.arm == "hot":
        run_hot_arm(args.model, out, **shared)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
