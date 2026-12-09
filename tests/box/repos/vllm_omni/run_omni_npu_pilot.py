"""Ascend 910B1 pilot runner for #937 (vLLM-Omni MiniMax-H3 Base T2VA).

Executes six independent arms inside an isolated single-NPU container against
the frozen MiniMax-H3 FL2VA checkpoint and records machine-verifiable receipts:
- ``cold-parent-1`` / ``cold-parent-2``: derive the frozen ``ParityRule``
- ``hot``: parent baseline, async ``POST /v1/videos`` 404 check, mandatory
  in-process no-op ``install`` -> ``uninstall`` attribution control, visible
  perturbation ``install`` -> ``check`` -> ``reset("state")`` -> ``uninstall``
  -> ``check``, in-flight ``/v1/videos/sync`` drain with active concurrent 503
  probe inside ``drain_window``, and recoverable target refusal
- ``cold-candidate``: independent cold start with ``visible_source.py`` mounted
  read-only over the registered DiT target module
- ``graph-refusal``: ``enforce_eager=False`` startup fails closed with
  ``restart_required`` and clean teardown
- ``fault-isolation``: drain timeout isolates public traffic (HTTP ``503``)
  until verified ``reset("respawn")`` and ``domain_empty`` cleanup

Every arm records the backend and the frozen parallel topology it was launched
with. Each ``video_sync`` qualification check asks for
``witness_policy="all_ranks"`` and then requires the merged on-path coverage to
span every expected rank; the zero-hit ``models`` control stays on the default
policy.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from subprocess import TimeoutExpired
from time import monotonic, sleep
from typing import Any

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_omni import (
    NativeOmniServeLab,
    VllmOmniConfig,
    encode_multipart_form,
)
from inferrsi.harness.executor.local_process import supervised_service
from tests.box.vllm_omni.media_parity import decode_mp4_with_pyav

TARGET_MODULE = (
    "vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral"
)
TARGET_FUNC = "minimax_h3_rf_v_to_x0"
QUALIFIED_TARGET = f"{TARGET_MODULE}:{TARGET_FUNC}"
ZERO_TARGET = (
    f"{TARGET_MODULE}:MiniMaxH3EulerAncestralEta0SchedulerAdapter.step_denoising"
)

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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _host_clock_attestation() -> dict[str, Any]:
    boot_id = None
    boot_path = Path("/proc/sys/kernel/random/boot_id")
    if boot_path.is_file():
        boot_id = boot_path.read_text(encoding="utf-8").strip()
    return {
        "hostname": platform.node(),
        "kernel_boot_id": boot_id,
        "clock_source": "CLOCK_MONOTONIC",
    }


def _make_noop_source(parent_source: str) -> str:
    needle = "x0 = xt + sigma_t * v"
    replacement = "delta_v = sigma_t * v\n    x0 = xt + delta_v"
    if needle not in parent_source:
        raise RuntimeError(f"Expected anchor {needle!r} not found")
    return parent_source.replace(needle, replacement, 1)


def _make_visible_source(parent_source: str) -> str:
    needle = "x0 = xt + sigma_t * v"
    replacement = "x0 = xt + sigma_t * v * 1.15"
    if needle not in parent_source:
        raise RuntimeError(f"Expected anchor {needle!r} not found")
    return parent_source.replace(needle, replacement, 1)


def _device_snapshot(device_prefix: str = "npu") -> dict[str, Any]:
    cmd = (
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv",
        ]
        if device_prefix == "cuda"
        else ["npu-smi", "info"]
    )
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15)
        return {"ok": True, "device_prefix": device_prefix, "lines": out.splitlines()}
    except Exception as exc:
        return {"ok": False, "device_prefix": device_prefix, "error": str(exc)}


def _npu_snapshot() -> dict[str, Any]:
    return _device_snapshot("npu")


def _package_versions() -> dict[str, str | None]:
    from importlib import metadata

    names = ("vllm", "vllm-ascend", "vllm-omni", "torch", "torch-npu", "mindiesd", "av")
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_head(checkout: Path) -> str | None:
    head = checkout / ".git" / "HEAD"
    try:
        raw = head.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    if raw.startswith("ref: "):
        try:
            return (checkout / ".git" / raw[5:]).read_text(encoding="utf-8").strip() or None
        except OSError:
            return None
    return raw


def _source_revisions() -> dict[str, str]:
    from importlib import metadata

    revisions: dict[str, str] = {}
    for name in ("vllm-omni", "vllm-ascend", "vllm"):
        commit = _git_head(Path("/vllm-workspace") / name)
        if commit:
            revisions[name] = commit
    for name in ("vllm-omni", "vllm-ascend", "vllm"):
        if name in revisions:
            continue
        try:
            raw = metadata.distribution(name).read_text("direct_url.json")
        except (metadata.PackageNotFoundError, FileNotFoundError):
            continue
        if not raw:
            continue
        try:
            commit = (json.loads(raw).get("vcs_info") or {}).get("commit_id")
        except json.JSONDecodeError:
            continue
        if commit:
            revisions[name] = commit
    return revisions


def _cann_version() -> str | None:
    candidates: list[Path] = []
    for env in ("ASCEND_TOOLKIT_HOME", "ASCEND_TOOLKIT_LATEST_HOME"):
        root = os.environ.get(env)
        if root:
            candidates.extend((Path(root) / "version.info", Path(root) / "opp" / "version.info"))
    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            key, _, value = line.partition("=")
            if key.strip().lower() == "version" and value.strip():
                return value.strip()
    return None


def _model_index(model_path: str) -> tuple[str | None, str | None]:
    root = Path(model_path)
    for candidate in (root / "model_index.json", *sorted(root.glob("*/model_index.json"))):
        if candidate.is_file():
            return candidate.relative_to(root).as_posix(), _sha256_file(candidate)
    return None, None


def _environment_snapshot(model_path: str) -> dict[str, Any]:
    model_index_path, model_index_sha256 = _model_index(model_path)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _package_versions(),
        "source_revisions": _source_revisions(),
        "cann_version": _cann_version(),
        "image": {
            "reference": os.environ.get("INFERRSI_PILOT_IMAGE"),
            "id": os.environ.get("INFERRSI_PILOT_IMAGE_ID"),
        },
        "model_index_path": model_index_path,
        "model_index_sha256": model_index_sha256,
    }


def _post_public_video_sync(
    base_url: str, fields: dict[str, Any], *, timeout_s: float = 1800.0
) -> tuple[int, bytes, dict[str, str], float, float]:
    port = int(base_url.rsplit(":", 1)[-1])
    body, content_type = encode_multipart_form(fields)
    sent_monotonic = monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    with closing(conn):
        conn.request(
            "POST",
            "/v1/videos/sync",
            body=body,
            headers={"Content-Type": content_type},
        )
        resp = conn.getresponse()
        data = resp.read()
        answered_monotonic = monotonic()
        return resp.status, data, dict(resp.getheaders()), sent_monotonic, answered_monotonic


def _post_public_async_videos(
    base_url: str, fields: dict[str, Any], *, timeout_s: float = 30.0
) -> tuple[int, bytes]:
    port = int(base_url.rsplit(":", 1)[-1])
    body, content_type = encode_multipart_form(fields)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    with closing(conn):
        conn.request("POST", "/v1/videos", body=body, headers={"Content-Type": content_type})
        resp = conn.getresponse()
        return resp.status, resp.read()


def _frozen_topology(
    *,
    device_prefix: str,
    num_gpus: int,
    ulysses_degree: int,
    ring_degree: int,
    use_hsdp: bool,
    hsdp_shard_size: int | None,
    hsdp_replicate_size: int | None,
    offload_mode: str | None,
) -> dict[str, Any]:
    """Record the backend and parallel mesh one campaign is frozen to.

    Every arm writes the same mapping into its ``evidence.json`` so the offline
    auditor can refuse a bundle whose arms were not launched on one backend and
    one topology. The CFG degree is not a runner option: ``_validate_hsdp_topology``
    already refuses CFG > 1, so it is not recorded as if it were configurable.
    """
    return {
        "device_prefix": device_prefix,
        "num_gpus": num_gpus,
        "ulysses_degree": ulysses_degree,
        "ring_degree": ring_degree,
        "use_hsdp": use_hsdp,
        "hsdp_shard_size": hsdp_shard_size,
        "hsdp_replicate_size": hsdp_replicate_size,
        "offload_mode": offload_mode,
    }


def _require_on_path_rank_coverage(
    receipt: dict[str, Any], *, label: str, num_gpus: int
) -> None:
    """Fail unless every expected rank witnessed the on-path target under ``all_ranks``.

    ``witness_policy="any_rank"`` accepts a positive total from a single rank, so a
    four-rank stage whose DiT target ran on rank 0 alone still merges to
    ``policy_satisfied=True``. A multi-rank qualification must therefore ask for
    ``all_ranks`` and then require the merged coverage to span the whole expected
    rank set. The zero-hit control targets stay on the default policy.
    """
    details = receipt.get("details") or {}
    policy = details.get("witness_policy")
    if policy != "all_ranks":
        raise RuntimeError(f"{label}: check witness policy {policy!r} is not 'all_ranks'")
    witness = (details.get("witnesses") or {}).get(QUALIFIED_TARGET)
    if not isinstance(witness, dict):
        raise RuntimeError(f"{label}: check receipt has no on-path witness for {QUALIFIED_TARGET}")
    expected = list(range(num_gpus))
    if witness.get("policy_satisfied") is not True:
        raise RuntimeError(
            f"{label}: on-path witness policy_satisfied={witness.get('policy_satisfied')!r} "
            f"with min_calls={witness.get('min_calls')!r} under all_ranks"
        )
    if sorted(witness.get("expected_ranks") or []) != expected:
        raise RuntimeError(
            f"{label}: on-path witness expected_ranks={witness.get('expected_ranks')!r} "
            f"!= {expected}"
        )
    if sorted(witness.get("ranks_hit") or []) != expected:
        raise RuntimeError(
            f"{label}: on-path witness ranks_hit={witness.get('ranks_hit')!r} does not cover "
            f"every expected rank {expected}"
        )


def _build_config(
    model_path: str,
    *,
    device_prefix: str = "npu",
    enforce_eager: bool = True,
    extra_env: dict[str, str] | None = None,
    num_gpus: int = 1,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    use_hsdp: bool = False,
    hsdp_shard_size: int | None = None,
    hsdp_replicate_size: int | None = None,
    init_timeout: int | None = None,
    stage_init_timeout: int | None = None,
    offload_mode: str | None = "layer",
) -> VllmOmniConfig:
    env = {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_OMNI_VIDEO_SYNC_TIMEOUT": "14400",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        **(
            {"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True"}
            if device_prefix == "npu"
            else {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        ),
        **(extra_env or {}),
    }
    engine_args: dict[str, Any] = {
        "enforce_eager": enforce_eager,
        "num_gpus": num_gpus,
        "distributed_executor_backend": "mp",
        "task_type": "fl2va",
        "trust_remote_code": True,
        "diffusion_attention_backend": "FLASH_ATTN",
    }
    if offload_mode and offload_mode != "none":
        engine_args["diffusion_offload_config"] = {
            "mode": offload_mode,
            "components": ["dit", "text_encoder"],
        }
    if ulysses_degree > 1:
        engine_args["ulysses_degree"] = ulysses_degree
    if ring_degree > 1:
        engine_args["ring_degree"] = ring_degree
    if use_hsdp:
        engine_args["use_hsdp"] = True
    if hsdp_shard_size is not None:
        engine_args["hsdp_shard_size"] = hsdp_shard_size
    if hsdp_replicate_size is not None:
        engine_args["hsdp_replicate_size"] = hsdp_replicate_size
    if init_timeout is not None:
        engine_args["init_timeout"] = init_timeout
    if stage_init_timeout is not None:
        engine_args["stage_init_timeout"] = stage_init_timeout
    return VllmOmniConfig(
        model=model_path,
        engine_args=engine_args,
        default_request_fields=dict(DEFAULT_REQUEST),
        allowed_modules=(TARGET_MODULE,),
        allowed_targets=(QUALIFIED_TARGET, ZERO_TARGET),
        preload_modules=(TARGET_MODULE,),
        env=env,
    )


def _make_launcher(work_dir: Path, *, drain_seconds: float | None = None):
    @contextmanager
    def launch(argv: list[str], count: int):
        env = dict(os.environ)
        with supervised_service(
            argv,
            work_dir,
            env,
            work_dir / f"owned-{count}",
            {"kind": "omni-npu-pilot"},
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
                    except TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
                try:
                    os.killpg(process.pid, 9)
                except ProcessLookupError:
                    pass
                deadline = monotonic() + 15.0
                while monotonic() < deadline:
                    try:
                        os.killpg(process.pid, 0)
                    except ProcessLookupError:
                        break
                    sleep(0.1)

    return launch


def _patch(box: Box, patch_id: str, base_hash: str, source: str) -> PatchSpec:
    identity = box.identity
    return PatchSpec(
        patch_id=patch_id,
        module=TARGET_MODULE,
        instance_id=identity.instance_id,
        generation=identity.generation,
        base_hash=base_hash,
        targets=(TARGET_FUNC,),
        source=source,
    )


def run_cold_arm(
    model_path: str,
    out_dir: Path,
    arm_name: str,
    *,
    request_fields: dict[str, Any],
    device_prefix: str = "npu",
    timeout_s: float = 2400.0,
    num_gpus: int = 1,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    use_hsdp: bool = False,
    hsdp_shard_size: int | None = None,
    hsdp_replicate_size: int | None = None,
    init_timeout: int | None = None,
    stage_init_timeout: int | None = None,
    drain_seconds: float | None = None,
    offload_mode: str | None = "layer",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _build_config(
        model_path,
        device_prefix=device_prefix,
        enforce_eager=True,
        num_gpus=num_gpus,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        use_hsdp=use_hsdp,
        hsdp_shard_size=hsdp_shard_size,
        hsdp_replicate_size=hsdp_replicate_size,
        init_timeout=init_timeout,
        stage_init_timeout=stage_init_timeout,
        offload_mode=offload_mode,
    )
    lab = NativeOmniServeLab(
        cfg,
        f"omni-{arm_name}",
        _make_launcher(out_dir, drain_seconds=drain_seconds),
        device_prefix=device_prefix,
    )
    t0 = monotonic()
    box = Box(lab, timeout=timeout_s)
    startup_s = monotonic() - t0
    try:
        src = box.source(TARGET_MODULE)
        mp4 = out_dir / f"{arm_name}.mp4"
        chk = box.check(
            "video_sync",
            {
                "prompt": request_fields["prompt"],
                "fields": request_fields,
                "artifact_path": str(mp4),
                "observe_targets": [QUALIFIED_TARGET, ZERO_TARGET],
                "witness_policy": "all_ranks",
            },
        )
        if chk.get("code") != "ok" or not mp4.is_file():
            raise RuntimeError(f"Cold arm {arm_name} check failed: {chk}")
        _require_on_path_rank_coverage(chk, label=arm_name, num_gpus=num_gpus)
        decoded = decode_mp4_with_pyav(mp4).summary()
        doc: dict[str, Any] = {
            "arm": arm_name,
            "device_prefix": device_prefix,
            "topology": _frozen_topology(
                device_prefix=device_prefix,
                num_gpus=num_gpus,
                ulysses_degree=ulysses_degree,
                ring_degree=ring_degree,
                use_hsdp=use_hsdp,
                hsdp_shard_size=hsdp_shard_size,
                hsdp_replicate_size=hsdp_replicate_size,
                offload_mode=offload_mode,
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "host_clock": _host_clock_attestation(),
            "model_path": model_path,
            "target": QUALIFIED_TARGET,
            "zero_target": ZERO_TARGET,
            "request_fields": request_fields,
            "startup_s": round(startup_s, 3),
            "startup": lab.startup,
            "environment": _environment_snapshot(model_path),
            "source_hash": src["details"]["source_hash"],
            "code_hash": src["details"]["bindings"][TARGET_FUNC]["code_hash"],
            "check_receipt": chk,
            "mp4_path": str(mp4),
            "mp4_sha256": _sha256_file(mp4),
            "decoded_summary": decoded,
        }
    finally:
        closed = box.close()
    doc["cleanup_ok"] = closed
    doc["cleanup_proof"] = lab.cleanup_proof
    doc["device_after"] = _device_snapshot(device_prefix)
    doc["npu_after"] = doc["device_after"]
    (out_dir / "evidence.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8"
    )
    return doc


def run_hot_arm(
    model_path: str,
    out_dir: Path,
    *,
    request_fields: dict[str, Any],
    device_prefix: str = "npu",
    timeout_s: float = 2400.0,
    num_gpus: int = 1,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    use_hsdp: bool = False,
    hsdp_shard_size: int | None = None,
    hsdp_replicate_size: int | None = None,
    init_timeout: int | None = None,
    stage_init_timeout: int | None = None,
    drain_seconds: float | None = None,
    offload_mode: str | None = "layer",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _build_config(
        model_path,
        device_prefix=device_prefix,
        enforce_eager=True,
        num_gpus=num_gpus,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        use_hsdp=use_hsdp,
        hsdp_shard_size=hsdp_shard_size,
        hsdp_replicate_size=hsdp_replicate_size,
        init_timeout=init_timeout,
        stage_init_timeout=stage_init_timeout,
        offload_mode=offload_mode,
    )
    lab = NativeOmniServeLab(
        cfg,
        "omni-hot",
        _make_launcher(out_dir, drain_seconds=drain_seconds),
        device_prefix=device_prefix,
    )
    t0 = monotonic()
    box = Box(lab, timeout=timeout_s)
    startup_s = monotonic() - t0
    try:
        src = box.source(TARGET_MODULE)
        parent_source = src["details"]["source"]
        base_hash = src["details"]["source_hash"]
        parent_code_hash = src["details"]["bindings"][TARGET_FUNC]["code_hash"]

        noop_source = _make_noop_source(parent_source)
        visible_source = _make_visible_source(parent_source)
        (out_dir / "parent_source.py").write_text(parent_source, encoding="utf-8")
        (out_dir / "noop_source.py").write_text(noop_source, encoding="utf-8")
        (out_dir / "visible_source.py").write_text(visible_source, encoding="utf-8")

        def run_video(name: str) -> dict[str, Any]:
            mp4 = out_dir / f"{name}.mp4"
            rec = box.check(
                "video_sync",
                {
                    "prompt": request_fields["prompt"],
                    "fields": request_fields,
                    "artifact_path": str(mp4),
                    "observe_targets": [QUALIFIED_TARGET, ZERO_TARGET],
                    "witness_policy": "all_ranks",
                },
            )
            if rec.get("code") != "ok" or not mp4.is_file():
                raise RuntimeError(f"Hot arm video check {name} failed: {rec}")
            _require_on_path_rank_coverage(rec, label=f"hot.{name}", num_gpus=num_gpus)
            return {
                "receipt": rec,
                "mp4_path": str(mp4),
                "mp4_sha256": _sha256_file(mp4),
                "decoded_summary": decode_mp4_with_pyav(mp4).summary(),
            }

        assert lab.base_url is not None
        async_status, _ = _post_public_async_videos(lab.base_url, {"prompt": "async-refused"})

        base_out = run_video("hot_parent")
        # Zero-hit control: it must stay on the default policy and outside the
        # all_ranks on-path coverage requirement, because no denoising runs here.
        models_out = box.check("models", {"observe_targets": [QUALIFIED_TARGET]})

        # Mandatory in-process no-op install -> uninstall control for rollback attribution.
        noop_install = box.install(_patch(box, "p-noop", base_hash, noop_source))
        noop_out = run_video("hot_noop")
        noop_uninstall = box.uninstall()
        after_noop_out = run_video("hot_after_noop_undo")

        vis_install = box.install(_patch(box, "p-visible", base_hash, visible_source))
        vis_out = run_video("hot_visible")
        state_reset = box.reset("state")
        vis_uninstall = box.uninstall()
        src_restored = box.source(TARGET_MODULE)
        restored_out = run_video("hot_restored")

        assert lab._socket is not None
        gate_mode = lab._socket.parent / "gate.mode"
        with ThreadPoolExecutor(max_workers=3) as pool:
            inflight_admitted_utc = datetime.now(timezone.utc).isoformat()
            inflight_fut = pool.submit(
                _post_public_video_sync, lab.base_url, request_fields, timeout_s=timeout_s
            )
            sleep(5.0)
            drain_called_monotonic = monotonic()
            install_fut = pool.submit(
                box.install, _patch(box, "p-drain-vis", base_hash, visible_source)
            )
            gate_deadline = monotonic() + 30.0
            while monotonic() < gate_deadline:
                if gate_mode.is_file() and gate_mode.read_bytes() == b"closed":
                    break
                sleep(0.05)

            probe_records: list[dict[str, Any]] = []
            probe_503: dict[str, Any] | None = None
            probe_deadline = monotonic() + 180.0
            while monotonic() < probe_deadline and not install_fut.done():
                st, _, _, sent_m, ans_m = _post_public_video_sync(
                    lab.base_url,
                    {**request_fields, "num_inference_steps": 1},
                    timeout_s=30.0,
                )
                entry = {"status": st, "sent_monotonic": sent_m, "answered_monotonic": ans_m}
                probe_records.append(entry)
                if st == 503:
                    probe_503 = entry
                    break
                sleep(0.25)

            in_st, in_bytes, in_hdrs, in_sent, in_ans = inflight_fut.result(timeout=timeout_s)
            drain_install_rec = install_fut.result(timeout=timeout_s)

        inflight_mp4 = out_dir / "inflight_old_activation.mp4"
        inflight_mp4.write_bytes(in_bytes)
        post_st, post_bytes, post_hdrs, post_sent, post_ans = _post_public_video_sync(
            lab.base_url, request_fields, timeout_s=timeout_s
        )
        post_mp4 = out_dir / "post_settle_new_activation.mp4"
        post_mp4.write_bytes(post_bytes)
        drain_undo = box.uninstall()

        in_hdr_l = {k.lower(): v for k, v in in_hdrs.items()}
        post_hdr_l = {k.lower(): v for k, v in post_hdrs.items()}
        server_admitted_in = (
            float(in_hdr_l["x-inferrsi-box-admitted-monotonic"])
            if "x-inferrsi-box-admitted-monotonic" in in_hdr_l
            else None
        )
        server_admitted_post = (
            float(post_hdr_l["x-inferrsi-box-admitted-monotonic"])
            if "x-inferrsi-box-admitted-monotonic" in post_hdr_l
            else None
        )
        drain_window = drain_install_rec["details"].get("drain_window", {})
        drain_record = {
            "host_clock": _host_clock_attestation(),
            "inflight_admitted_utc": inflight_admitted_utc,
            "inflight_server_admitted_monotonic": server_admitted_in,
            "inflight_sent_monotonic": in_sent,
            "inflight_answered_monotonic": in_ans,
            "drain_called_monotonic": drain_called_monotonic,
            "server_admitted_before_drain": (
                server_admitted_in is not None
                and bool(drain_window)
                and server_admitted_in < drain_window["started_monotonic"]
            ),
            "drain_window": drain_window,
            "probe_503": probe_503,
            "probe_503_inside_drain_window": (
                probe_503 is not None
                and bool(drain_window)
                and drain_window["started_monotonic"] <= probe_503["sent_monotonic"]
                and probe_503["answered_monotonic"] <= drain_window["settled_monotonic"]
            ),
            "probe_records": probe_records,
            "inflight_status": in_st,
            "inflight_request_id": in_hdrs.get("X-Request-Id"),
            "inflight_mp4_path": str(inflight_mp4),
            "inflight_mp4_sha256": _sha256_file(inflight_mp4),
            "inflight_decoded_summary": (
                decode_mp4_with_pyav(inflight_mp4).summary() if in_st == 200 else None
            ),
            "drain_install_receipt": drain_install_rec,
            "post_settle_server_admitted_monotonic": server_admitted_post,
            "post_settle_sent_monotonic": post_sent,
            "post_settle_answered_monotonic": post_ans,
            "post_settle_after_settle": (
                server_admitted_post is not None
                and bool(drain_window)
                and server_admitted_post >= drain_window["settled_monotonic"]
            ),
            "post_settle_status": post_st,
            "post_settle_request_id": post_hdrs.get("X-Request-Id"),
            "post_settle_mp4_path": str(post_mp4),
            "post_settle_mp4_sha256": _sha256_file(post_mp4),
            "post_settle_decoded_summary": (
                decode_mp4_with_pyav(post_mp4).summary() if post_st == 200 else None
            ),
            "drain_undo_receipt": drain_undo,
        }

        bad_target_rec = box.install(
            PatchSpec(
                patch_id="p-bad-target",
                module=TARGET_MODULE,
                instance_id=box.identity.instance_id,
                generation=box.identity.generation,
                base_hash=base_hash,
                targets=("nonexistent_symbol",),
                source=parent_source,
            )
        )
        post_refusal_models = box.check("models", {"observe_targets": [QUALIFIED_TARGET]})

        doc = {
            "arm": "hot",
            "device_prefix": device_prefix,
            "topology": _frozen_topology(
                device_prefix=device_prefix,
                num_gpus=num_gpus,
                ulysses_degree=ulysses_degree,
                ring_degree=ring_degree,
                use_hsdp=use_hsdp,
                hsdp_shard_size=hsdp_shard_size,
                hsdp_replicate_size=hsdp_replicate_size,
                offload_mode=offload_mode,
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "host_clock": _host_clock_attestation(),
            "model_path": model_path,
            "target": QUALIFIED_TARGET,
            "zero_target": ZERO_TARGET,
            "request_fields": request_fields,
            "startup_s": round(startup_s, 3),
            "startup": lab.startup,
            "environment": _environment_snapshot(model_path),
            "async_videos_route_status": async_status,
            "parent_source_hash": base_hash,
            "parent_code_hash": parent_code_hash,
            "restored_code_hash": src_restored["details"]["bindings"][TARGET_FUNC]["code_hash"],
            "base": base_out,
            "models_zero_hit": models_out,
            "noop_install": noop_install,
            "noop": noop_out,
            "noop_uninstall": noop_uninstall,
            "after_noop_undo": after_noop_out,
            "visible_install": vis_install,
            "visible": vis_out,
            "state_reset": state_reset,
            "visible_uninstall": vis_uninstall,
            "restored": restored_out,
            "inflight_drain": drain_record,
            "recoverable_refusal": bad_target_rec,
            "post_refusal_models": post_refusal_models,
        }
    finally:
        closed = box.close()
    doc["cleanup_ok"] = closed
    doc["cleanup_proof"] = lab.cleanup_proof
    doc["device_after"] = _device_snapshot(device_prefix)
    doc["npu_after"] = doc["device_after"]
    (out_dir / "evidence.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8"
    )
    return doc


def run_graph_refusal_arm(
    model_path: str,
    out_dir: Path,
    *,
    device_prefix: str = "npu",
    timeout_s: float = 900.0,
    num_gpus: int = 1,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    use_hsdp: bool = False,
    hsdp_shard_size: int | None = None,
    hsdp_replicate_size: int | None = None,
    init_timeout: int | None = None,
    stage_init_timeout: int | None = None,
    drain_seconds: float | None = None,
    offload_mode: str | None = "layer",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _build_config(
        model_path,
        device_prefix=device_prefix,
        enforce_eager=False,
        num_gpus=num_gpus,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        use_hsdp=use_hsdp,
        hsdp_shard_size=hsdp_shard_size,
        hsdp_replicate_size=hsdp_replicate_size,
        init_timeout=init_timeout,
        stage_init_timeout=stage_init_timeout,
        offload_mode=offload_mode,
    )
    lab = NativeOmniServeLab(
        cfg,
        "omni-graph-refusal",
        _make_launcher(out_dir, drain_seconds=drain_seconds),
        device_prefix=device_prefix,
    )
    refused_code = None
    refused_reason = None
    try:
        box = Box(lab, timeout=timeout_s)
        box.close()
    except BoxError as exc:
        refused_code = exc.code
        refused_reason = str(exc)
    device_after = _device_snapshot(device_prefix)
    doc = {
        "arm": "graph-refusal",
        "device_prefix": device_prefix,
        "topology": _frozen_topology(
            device_prefix=device_prefix,
            num_gpus=num_gpus,
            ulysses_degree=ulysses_degree,
            ring_degree=ring_degree,
            use_hsdp=use_hsdp,
            hsdp_shard_size=hsdp_shard_size,
            hsdp_replicate_size=hsdp_replicate_size,
            offload_mode=offload_mode,
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host_clock": _host_clock_attestation(),
        "model_path": model_path,
        "environment": _environment_snapshot(model_path),
        "refused_code": refused_code,
        "refused_reason": refused_reason,
        "cleanup_proof": lab.cleanup_proof,
        "device_after": device_after,
        "npu_after": device_after,
    }
    (out_dir / "evidence.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8"
    )
    return doc


def run_fault_isolation_arm(
    model_path: str,
    out_dir: Path,
    *,
    request_fields: dict[str, Any],
    device_prefix: str = "npu",
    timeout_s: float = 2400.0,
    num_gpus: int = 1,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    use_hsdp: bool = False,
    hsdp_shard_size: int | None = None,
    hsdp_replicate_size: int | None = None,
    init_timeout: int | None = None,
    stage_init_timeout: int | None = None,
    drain_seconds: float | None = None,
    offload_mode: str | None = "layer",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _build_config(
        model_path,
        device_prefix=device_prefix,
        enforce_eager=True,
        num_gpus=num_gpus,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        use_hsdp=use_hsdp,
        hsdp_shard_size=hsdp_shard_size,
        hsdp_replicate_size=hsdp_replicate_size,
        init_timeout=init_timeout,
        stage_init_timeout=stage_init_timeout,
        offload_mode=offload_mode,
    )
    lab = NativeOmniServeLab(
        cfg,
        "omni-fault-isolation",
        _make_launcher(out_dir, drain_seconds=drain_seconds),
        device_prefix=device_prefix,
    )
    box = Box(lab, timeout=timeout_s)
    try:
        src = box.source(TARGET_MODULE)
        parent_source = src["details"]["source"]
        base_hash = src["details"]["source_hash"]
        visible_source = _make_visible_source(parent_source)
        assert lab.base_url is not None

        with ThreadPoolExecutor(max_workers=2) as pool:
            inflight_fut = pool.submit(
                _post_public_video_sync, lab.base_url, request_fields, timeout_s=timeout_s
            )
            sleep(4.0)
            prev_timeout = box._timeout
            box._timeout = 1.0
            try:
                timed_out = box.install(_patch(box, "p-timeout", base_hash, visible_source))
            finally:
                box._timeout = prev_timeout
            sleep(2.0)
            iso_status, _, _, _, _ = _post_public_video_sync(
                lab.base_url,
                {**request_fields, "num_inference_steps": 1},
                timeout_s=30.0,
            )
            try:
                inflight_fut.result(timeout=timeout_s)
            except Exception:
                pass

        respawn_rec = box.reset("respawn")
        cleanup_before_respawn = lab.cleanup_proof
        post_respawn_models = box.check("models", {"observe_targets": [QUALIFIED_TARGET]})
        doc = {
            "arm": "fault-isolation",
            "device_prefix": device_prefix,
            "topology": _frozen_topology(
                device_prefix=device_prefix,
                num_gpus=num_gpus,
                ulysses_degree=ulysses_degree,
                ring_degree=ring_degree,
                use_hsdp=use_hsdp,
                hsdp_shard_size=hsdp_shard_size,
                hsdp_replicate_size=hsdp_replicate_size,
                offload_mode=offload_mode,
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "host_clock": _host_clock_attestation(),
            "model_path": model_path,
            "environment": _environment_snapshot(model_path),
            "timed_out_receipt": timed_out,
            "isolated_after_timeout": timed_out["code"] in {"in_doubt", "deadline_exceeded"},
            "isolated_public_http_status": iso_status,
            "cleanup_before_respawn": cleanup_before_respawn,
            "respawn_receipt": respawn_rec,
            "post_respawn_models": post_respawn_models,
        }
    finally:
        closed = box.close()
    doc["cleanup_ok"] = closed
    doc["cleanup_proof"] = lab.cleanup_proof
    doc["device_after"] = _device_snapshot(device_prefix)
    doc["npu_after"] = doc["device_after"]
    (out_dir / "evidence.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8"
    )
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="vLLM-Omni Box diffusion pilot runner (Ascend NPU and CUDA GPU)"
    )
    parser.add_argument(
        "--arm",
        choices=(
            "cold-parent-1",
            "cold-parent-2",
            "cold-candidate",
            "hot",
            "graph-refusal",
            "fault-isolation",
        ),
        required=True,
    )
    parser.add_argument(
        "--device-prefix",
        choices=("npu", "cuda"),
        default="npu",
        help="Target accelerator prefix passed to NativeOmniServeLab (default: npu)",
    )
    parser.add_argument("--model", required=True, help="Local path to MiniMax-H3 root directory")
    parser.add_argument("--output", required=True, help="Output directory for this arm")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--timeout", type=float, default=2400.0)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--ulysses-degree", type=int, default=1)
    parser.add_argument("--ring-degree", type=int, default=1)
    parser.add_argument("--use-hsdp", action="store_true")
    parser.add_argument("--hsdp-shard-size", type=int, default=None)
    parser.add_argument("--hsdp-replicate-size", type=int, default=None)
    parser.add_argument("--offload-mode", default="layer")
    parser.add_argument("--init-timeout", type=int, default=None)
    parser.add_argument("--stage-init-timeout", type=int, default=None)
    parser.add_argument("--drain-seconds", type=float, default=None)
    args = parser.parse_args(argv)

    req = {
        **DEFAULT_REQUEST,
        "width": args.width,
        "height": args.height,
        "num_inference_steps": args.steps,
        "seed": args.seed,
        "extra_params": {"task": "t2va", "duration": args.duration},
    }
    topo_kwargs: dict[str, Any] = {
        "device_prefix": args.device_prefix,
        "num_gpus": args.num_gpus,
        "ulysses_degree": args.ulysses_degree,
        "ring_degree": args.ring_degree,
        "use_hsdp": args.use_hsdp,
        "hsdp_shard_size": args.hsdp_shard_size,
        "hsdp_replicate_size": args.hsdp_replicate_size,
        "offload_mode": args.offload_mode,
        "init_timeout": args.init_timeout,
        "stage_init_timeout": args.stage_init_timeout,
        "drain_seconds": args.drain_seconds,
    }
    out = Path(args.output)
    if args.arm in ("cold-parent-1", "cold-parent-2", "cold-candidate"):
        run_cold_arm(
            args.model, out, args.arm, request_fields=req, timeout_s=args.timeout, **topo_kwargs
        )
    elif args.arm == "hot":
        run_hot_arm(args.model, out, request_fields=req, timeout_s=args.timeout, **topo_kwargs)
    elif args.arm == "graph-refusal":
        run_graph_refusal_arm(args.model, out, timeout_s=args.timeout, **topo_kwargs)
    elif args.arm == "fault-isolation":
        run_fault_isolation_arm(
            args.model, out, request_fields=req, timeout_s=args.timeout, **topo_kwargs
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
