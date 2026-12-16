"""Multi-process CPU contract tests for NativeOmniServeLab and vLLM-Omni Box."""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from pathlib import Path
from subprocess import TimeoutExpired
from time import monotonic, sleep

import pytest

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_omni import (
    NativeOmniServeLab,
    VllmOmniConfig,
    encode_multipart_form,
)
from inferrsi.harness.executor.local_process import supervised_service

MODULE = "omni_native_fixture"
TARGET = f"{MODULE}:minimax_h3_rf_v_to_x0"
ZERO_TARGET = f"{MODULE}:unentered_dit_helper"
SRC = Path(__file__).resolve().parents[3] / "src"

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="native Omni Box uses Unix sockets and flock"
)


def _launch(
    tmp_path: Path,
    *,
    extra_env: dict[str, str] | None = None,
    enforce_eager: bool = True,
    num_gpus: int = 1,
    allowed_modules: tuple[str, ...] = (MODULE,),
):
    pkg = tmp_path / "vllm_omni" / "diffusion"
    pkg.mkdir(parents=True, exist_ok=True)
    for directory in (pkg, pkg.parent):
        (directory / "__init__.py").touch()
    (pkg / "diffusion_engine.py").write_text(
        "from omni_native_fixture import DiffusionEngine\n", encoding="utf-8"
    )
    (tmp_path / "sitecustomize.py").write_text(
        "import os\nos.environ['OMNI_DOWNSTREAM_SITECUSTOMIZE'] = 'loaded'\n", encoding="utf-8"
    )
    executable = tmp_path / "vllm-omni-cli"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import sys\nfrom omni_native_fixture import serve\n"
        "if __name__ == '__main__':\n    serve(sys.argv[1:])\n",
        encoding="utf-8",
    )
    executable.chmod(0o700)

    config = VllmOmniConfig(
        model="MiniMax-H3-fixture",
        engine_args={
            "enforce_eager": enforce_eager,
            "num_gpus": num_gpus,
            "distributed_executor_backend": "mp",
            "worker_extension_cls": f"{MODULE}.FixtureDiffusionExtension",
        },
        default_request_fields={
            "seed": 1101,
            "num_inference_steps": 4,
            "aspect_ratio": "16:9",
            "fps": 24,
            "extra_params": {"task": "t2va", "duration": 2.0},
        },
        allowed_modules=allowed_modules,
        allowed_targets=(TARGET, ZERO_TARGET),
        env=extra_env or {},
    )

    @contextmanager
    def launch(argv, count):
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(map(str, (tmp_path, SRC, Path(__file__).parent))),
        }
        with supervised_service(
            argv,
            tmp_path,
            env,
            tmp_path / f"owned-{count}",
            {"kind": "native-omni-box-fixture"},
        ) as domain:
            process, _ = domain
            try:
                yield domain
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=4)
                    except TimeoutExpired:
                        pass

    lab = NativeOmniServeLab(config, "cpu-omni-fixture", launch, executable=str(executable))
    box = Box(lab, timeout=15.0)
    return lab, box


def _post_public_route(
    lab: NativeOmniServeLab, path: str, fields: dict[str, object]
) -> tuple[int, bytes, dict]:
    port = int(lab.base_url.rsplit(":", 1)[-1])
    body, content_type = encode_multipart_form(fields)
    conn = HTTPConnection("127.0.0.1", port, timeout=15)
    with closing(conn):
        conn.request("POST", path, body=body, headers={"Content-Type": content_type})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, data, dict(resp.getheaders())


def _post_public_video_sync(
    lab: NativeOmniServeLab, fields: dict[str, object]
) -> tuple[int, bytes, dict]:
    return _post_public_route(lab, "/v1/videos/sync", fields)


def _parse_fake_mp4(raw: bytes) -> dict:
    assert raw.startswith(b"FAKE_MP4:")
    return json.loads(raw[len(b"FAKE_MP4:") :].decode("utf-8"))


def _patch(
    box: Box,
    patch_id: str,
    base_hash: str,
    source: str,
    *,
    module: str = MODULE,
    targets: tuple[str, ...] = ("minimax_h3_rf_v_to_x0",),
) -> PatchSpec:
    identity = box.identity
    return PatchSpec(
        patch_id=patch_id,
        module=module,
        instance_id=identity.instance_id,
        generation=identity.generation,
        base_hash=base_hash,
        targets=targets,
        source=source,
    )


def test_five_operations_witness_cold_parity_and_noop_rollback_attribution(tmp_path: Path):
    lab, box = _launch(tmp_path)
    try:
        assert lab.startup is not None
        assert lab.startup["stage_id"] == 0
        assert lab.startup["worker"]["enforce_eager"] is True
        assert lab.startup["worker"]["diffusion_use_graph"] is False

        src = box.source(MODULE)
        assert src["code"] == "ok"
        parent_source = src["details"]["source"]
        base_hash = src["details"]["source_hash"]
        parent_code_hash = src["details"]["bindings"]["minimax_h3_rf_v_to_x0"]["code_hash"]

        art_base = tmp_path / "base.mp4"
        base_check = box.check(
            "video_sync",
            {
                "prompt": "Ori in snowy forest",
                "fields": {"seed": 1101, "num_inference_steps": 4},
                "artifact_path": str(art_base),
                "observe_targets": [TARGET, ZERO_TARGET],
            },
        )
        assert base_check["code"] == "ok"
        assert box.accept_evidence(base_check)
        worker_pid = lab.startup["worker"]["pid"]
        target_witness = base_check["details"]["witnesses"][TARGET]
        zero_witness = base_check["details"]["witnesses"][ZERO_TARGET]
        # Same /v1/videos/sync request proves both on-path hit and off-path zero witness
        # bound to the same activation, stage_id, rank, and worker PID.
        assert target_witness["hit"] is True
        assert target_witness["calls"] == 8
        assert target_witness["stage_id"] == 0
        assert target_witness["rank"] == 0
        assert target_witness["pid"] == worker_pid
        assert zero_witness["hit"] is False
        assert zero_witness["calls"] == 0
        assert zero_witness["stage_id"] == 0
        assert zero_witness["rank"] == 0
        assert zero_witness["pid"] == worker_pid
        assert zero_witness["code_hash"]
        assert art_base.is_file()
        base_payload = _parse_fake_mp4(art_base.read_bytes())

        # Unrelated GET /v1/models route control (supplementary, not replacing same-request zero).
        models_check = box.check("models", {"observe_targets": [TARGET]})
        assert models_check["code"] == "ok"
        assert models_check["details"]["witnesses"][TARGET]["calls"] == 0
        assert models_check["details"]["output"]["models"] == ["MiniMax-H3-fixture"]

        # In-process no-op install -> uninstall control for rollback attribution.
        noop_source = parent_source.replace(
            "return xt + sigma_t * v",
            "delta = sigma_t * v\n    return xt + delta",
        )
        noop_install = box.install(_patch(box, "p-noop", base_hash, noop_source))
        assert noop_install["code"] == "ok"
        art_noop = tmp_path / "noop.mp4"
        noop_check = box.check(
            "video_sync",
            {
                "prompt": "Ori in snowy forest",
                "fields": {"seed": 1101, "num_inference_steps": 4},
                "artifact_path": str(art_noop),
            },
        )
        assert noop_check["code"] == "ok"
        assert noop_check["details"]["witnesses"][TARGET]["calls"] == 8
        assert _parse_fake_mp4(art_noop.read_bytes()) == base_payload

        noop_undo = box.uninstall()
        assert noop_undo["code"] == "ok"
        art_after_noop_undo = tmp_path / "after_noop_undo.mp4"
        after_noop = box.check(
            "video_sync",
            {
                "prompt": "Ori in snowy forest",
                "fields": {"seed": 1101, "num_inference_steps": 4},
                "artifact_path": str(art_after_noop_undo),
            },
        )
        assert after_noop["code"] == "ok"
        assert _parse_fake_mp4(art_after_noop_undo.read_bytes()) == base_payload

        # Visible numerical perturbation patch -> hot output changes, uninstall restores base.
        visible_source = parent_source.replace(
            "return xt + sigma_t * v",
            "return xt + sigma_t * v + 0.5",
        )
        vis_install = box.install(_patch(box, "p-vis", base_hash, visible_source))
        assert vis_install["code"] == "ok"
        art_vis = tmp_path / "vis.mp4"
        vis_check = box.check(
            "video_sync",
            {
                "prompt": "Ori in snowy forest",
                "fields": {"seed": 1101, "num_inference_steps": 4},
                "artifact_path": str(art_vis),
            },
        )
        assert vis_check["code"] == "ok"
        assert vis_check["details"]["witnesses"][TARGET]["calls"] == 8
        vis_payload = _parse_fake_mp4(art_vis.read_bytes())
        assert vis_payload["values"] != base_payload["values"]

        # State reset preserves installed patch and advances generation.
        rst = box.reset("state")
        assert rst["code"] == "ok"
        assert rst["details"]["patch_stack"] == ["p-vis"]

        # Uninstall + state check restores parent bytecode and exact output.
        undo = box.uninstall()
        assert undo["code"] == "ok"
        assert undo["details"]["patch_stack"] == []
        src_after = box.source(MODULE)
        assert (
            src_after["details"]["bindings"]["minimax_h3_rf_v_to_x0"]["code_hash"]
            == parent_code_hash
        )

        art_restored = tmp_path / "restored.mp4"
        restored_check = box.check(
            "video_sync",
            {
                "prompt": "Ori in snowy forest",
                "fields": {"seed": 1101, "num_inference_steps": 4},
                "artifact_path": str(art_restored),
            },
        )
        assert restored_check["code"] == "ok"
        assert _parse_fake_mp4(art_restored.read_bytes()) == base_payload
    finally:
        assert box.close() is True
        assert lab.cleanup_proof is not None and lab.cleanup_proof["domain_empty"] is True


def test_inflight_video_sync_drains_and_concurrent_admission_returns_503(tmp_path: Path):
    async_sentinel = tmp_path / "async_dispatched.txt"
    lab, box = _launch(tmp_path, extra_env={"OMNI_FIXTURE_ASYNC_SENTINEL": str(async_sentinel)})
    try:
        src = box.source(MODULE)
        parent_source = src["details"]["source"]
        base_hash = src["details"]["source_hash"]
        visible_source = parent_source.replace(
            "return xt + sigma_t * v",
            "return xt + sigma_t * v + 1.0",
        )

        # Unqualified async POST /v1/videos must be refused (404) before reaching the ASGI app
        # or starting any worker execution (sentinel file remains absent).
        st_async, _, _ = _post_public_route(
            lab, "/v1/videos", {"prompt": "async-refused", "seed": 1101, "num_inference_steps": 1}
        )
        assert st_async == 404
        assert not async_sentinel.exists()

        # Baseline output before switch.
        status_pre, raw_pre, _ = _post_public_video_sync(
            lab, {"prompt": "inflight-test", "seed": 1101, "num_inference_steps": 2}
        )
        assert status_pre == 200
        pre_payload = _parse_fake_mp4(raw_pre)

        with ThreadPoolExecutor(max_workers=3) as pool:
            inflight_admitted_at = monotonic()
            inflight_future = pool.submit(
                _post_public_video_sync,
                lab,
                {
                    "prompt": "inflight-test",
                    "seed": 1101,
                    "num_inference_steps": 2,
                    "delay_s": 0.4,
                    # Exercises post-worker response assembly still holding the ASGI lease.
                    "post_worker_delay_s": 0.6,
                },
            )
            # Wait until the slow request is actively inside the server.
            sleep(0.2)
            drain_request_at = monotonic()
            assert inflight_admitted_at < drain_request_at
            install_future = pool.submit(
                box.install,
                _patch(box, "p-drain", base_hash, visible_source),
            )
            # Wait until Box has closed the admission gate before sending the 503 probe
            # so probe_sent is strictly after drain start.
            gate_mode = lab._socket.parent / "gate.mode"
            gate_deadline = monotonic() + 3.0
            while monotonic() < gate_deadline:
                if gate_mode.is_file() and gate_mode.read_bytes() == b"closed":
                    break
                sleep(0.01)

            # Actively probe /v1/videos/sync after drain started -> must observe HTTP 503
            # with send/response timestamps strictly inside the Box drain window.
            probe_503: tuple[float, float] | None = None
            deadline = monotonic() + 4.0
            while monotonic() < deadline:
                send_ts = monotonic()
                st, _, _ = _post_public_video_sync(
                    lab, {"prompt": "during-drain", "seed": 1101, "num_inference_steps": 1}
                )
                recv_ts = monotonic()
                if st == 503:
                    probe_503 = (send_ts, recv_ts)
                    break
                sleep(0.05)

            inflight_status, inflight_raw, inflight_headers = inflight_future.result(timeout=15.0)
            inflight_released_at = monotonic()
            install_receipt = install_future.result(timeout=15.0)

        assert probe_503 is not None, "expected HTTP 503 when probing /v1/videos/sync during drain"
        drain_window = install_receipt["details"]["drain_window"]
        probe_sent, probe_answered = probe_503
        # Server-side ASGI lease acquisition timestamp proves the in-flight request was
        # admitted under the old activation before drain began.
        hdr_lower = {k.lower(): v for k, v in inflight_headers.items()}
        assert "x-inferrsi-box-admitted-monotonic" in hdr_lower
        server_admitted_at = float(hdr_lower["x-inferrsi-box-admitted-monotonic"])
        assert server_admitted_at < drain_window["started_monotonic"]
        assert drain_window["started_monotonic"] <= probe_sent
        assert probe_answered <= drain_window["settled_monotonic"]
        # Drain must not acquire leases before the worker + post-worker response assembly finished.
        assert drain_window["leases_drained_monotonic"] >= server_admitted_at + 0.9
        assert drain_window["settled_monotonic"] >= drain_window["leases_drained_monotonic"]
        assert inflight_status == 200
        assert _parse_fake_mp4(inflight_raw) == pre_payload
        assert install_receipt["code"] == "ok"

        # After switch settles, the previously refused request is admitted under the new activation.
        retry_sent = monotonic()
        assert retry_sent >= drain_window["settled_monotonic"]
        assert inflight_released_at <= retry_sent
        status_post, raw_post, post_headers = _post_public_video_sync(
            lab, {"prompt": "during-drain", "seed": 1101, "num_inference_steps": 2}
        )
        post_hdr_lower = {k.lower(): v for k, v in post_headers.items()}
        assert float(post_hdr_lower["x-inferrsi-box-admitted-monotonic"]) >= drain_window[
            "settled_monotonic"
        ]
        assert status_post == 200
        post_payload = _parse_fake_mp4(raw_post)
        assert post_payload["values"] != pre_payload["values"]
    finally:
        assert box.close() is True


def test_refusals_recoverable_errors_and_commit_failure_isolation_respawn(tmp_path: Path):
    # 1) Non-eager / graph mode startup fails closed with restart_required.
    with pytest.raises(BoxError) as exc_info:
        _launch(tmp_path / "graph", enforce_eager=False)
    assert exc_info.value.code == "restart_required"

    # 2) Recoverable target/syntax/workload refusals do not isolate the server.
    lab, box = _launch(tmp_path / "rec")
    try:
        src = box.source(MODULE)
        parent_source = src["details"]["source"]
        base_hash = src["details"]["source_hash"]

        # Disallowed module rejected cleanly.
        bad_mod = box.install(
            _patch(box, "p-bad-mod", base_hash, "x = 1\n", module="os", targets=("path",))
        )
        assert bad_mod["code"] == "restart_required"
        assert not box.isolated

        # Unknown / invalid target rejected cleanly.
        bad_target = box.install(
            _patch(box, "p-bad-tgt", base_hash, parent_source, targets=("nonexistent_fn",))
        )
        assert bad_target["code"] in {"restart_required", "invalid_request", "binding_mismatch"}
        assert not box.isolated

        # Single-request HTTP 500 workload error is recoverable.
        failed_check = box.check("video_sync", {"prompt": "__FAIL__"})
        assert failed_check["code"] == "workload_error"
        assert not box.isolated

        # Malformed X-Inference-Time-S header fails without overwriting an existing artifact path,
        # and a valid replacement preserves restrictive 0600 permissions and works with long names.
        preserved_artifact = tmp_path / "rec" / "existing.mp4"
        preserved_artifact.parent.mkdir(parents=True, exist_ok=True)
        preserved_artifact.write_bytes(b"ORIGINAL_ARTIFACT_BYTES")
        os.chmod(preserved_artifact, 0o600)
        bad_hdr_check = box.check(
            "video_sync",
            {"prompt": "__BAD_HEADER__", "artifact_path": str(preserved_artifact)},
        )
        assert bad_hdr_check["code"] == "workload_error"
        assert not box.isolated
        assert preserved_artifact.read_bytes() == b"ORIGINAL_ARTIFACT_BYTES"
        assert (preserved_artifact.stat().st_mode & 0o777) == 0o600

        # Valid write over an existing 0600 artifact preserves mode 0600.
        overwrite_check = box.check(
            "video_sync",
            {"prompt": "overwrite-0600", "artifact_path": str(preserved_artifact)},
        )
        assert overwrite_check["code"] == "ok"
        assert (preserved_artifact.stat().st_mode & 0o777) == 0o600
        assert _parse_fake_mp4(preserved_artifact.read_bytes())["prompt"] == "overwrite-0600"

        # Valid 230-byte ASCII filename succeeds without tripping NAME_MAX (255 bytes).
        long_name = ("a" * 226) + ".mp4"
        long_artifact = tmp_path / "rec" / long_name
        long_check = box.check(
            "video_sync",
            {"prompt": "long-name", "artifact_path": str(long_artifact)},
        )
        assert long_check["code"] == "ok"
        assert long_artifact.is_file()
        assert (long_artifact.stat().st_mode & 0o777) == 0o600

        # Subsequent valid hot patch and check still succeed.
        valid_source = parent_source.replace(
            "return xt + sigma_t * v",
            "return xt + sigma_t * v + 0.25",
        )
        ok_install = box.install(_patch(box, "p-ok", base_hash, valid_source))
        assert ok_install["code"] == "ok"
        ok_check = box.check("video_sync", {"prompt": "still alive"})
        assert ok_check["code"] == "ok"
    finally:
        assert box.close() is True

    # 3) Unrecoverable commit failure isolates admission (503) until verified respawn.
    lab2, box2 = _launch(tmp_path / "iso", extra_env={"OMNI_FIXTURE_FAIL_COMMIT": "1"})
    try:
        src2 = box2.source(MODULE)
        base_hash2 = src2["details"]["source_hash"]
        parent2 = src2["details"]["source"]
        cand2 = parent2.replace("return xt + sigma_t * v", "return xt + sigma_t * v + 2.0")
        failed = box2.install(_patch(box2, "p-fail", base_hash2, cand2))
        assert failed["code"] == "in_doubt"
        assert box2.isolated is True

        # Isolated server refuses new public traffic with 503.
        st_iso, _, _ = _post_public_video_sync(lab2, {"prompt": "after-isolation"})
        assert st_iso == 503

        # Respawn proves old process domain empty and restores clean parent service.
        lab2.config = VllmOmniConfig(
            **{**lab2.config.to_dict(), "env": {}},
        )
        respawned = box2.reset("respawn")
        assert respawned["code"] == "ok"
        assert lab2.cleanup_proof is not None and lab2.cleanup_proof["domain_empty"] is True
        assert not box2.isolated
        recovered = box2.check("video_sync", {"prompt": "after-respawn"})
        assert recovered["code"] == "ok"
        assert recovered["details"]["witnesses"][TARGET]["calls"] == 8
    finally:
        assert box2.close() is True
        assert lab2.cleanup_proof is not None and lab2.cleanup_proof["domain_empty"] is True


def test_two_rank_workers_allow_external_imports_and_enforce_module_edit_policy(tmp_path: Path):
    ext_pkg = tmp_path / "ext_ops_pkg" / "ops"
    ext_pkg.mkdir(parents=True)
    (tmp_path / "ext_ops_pkg" / "__init__.py").touch()
    (ext_pkg / "__init__.py").touch()
    (ext_pkg / "fast_kernel.py").write_text("VALUE = 1.5\n", encoding="utf-8")
    _, box = _launch(tmp_path, num_gpus=2, allowed_modules=(MODULE,))
    try:
        src = box.source(MODULE)["details"]
        source, base_hash = src["source"], src["source_hash"]

        # Editing a module outside allowed_modules is still refused.
        refused = box.install(
            _patch(
                box,
                "denied-edit",
                base_hash,
                "VALUE = 2.0\n",
                module="ext_ops_pkg.ops.fast_kernel",
                targets=(),
            )
        )
        assert refused["code"] == "restart_required"
        assert not box.isolated

        # Importing an unloaded external runtime package inside an allowed module succeeds
        # (matching rsipod), for both function-local and top-level imports.
        local_source = source.replace(
            "return xt + sigma_t * v",
            "from ext_ops_pkg.ops.fast_kernel import VALUE\n    return xt + sigma_t * v + VALUE",
        )
        installed_local = box.install(
            _patch(box, "local-ext-import", base_hash, local_source, targets=())
        )
        assert installed_local["code"] == "ok", installed_local["details"]
        participants = installed_local["details"]["participants"]
        assert set(participants) == {"stage0/rank0", "stage0/rank1"}
        assert all(receipt["code"] == "ok" for receipt in participants.values())
        check_local = box.check(
            "video_sync", {"prompt": "ext-local", "witness_policy": "all_ranks"}
        )
        assert check_local["code"] == "ok"
        assert check_local["details"]["witnesses"][TARGET]["ranks_hit"] == [0, 1]
        assert box.uninstall()["code"] == "ok"

        top_source = (
            source.replace("return xt + sigma_t * v", "return xt + sigma_t * v + VALUE")
            + "\nfrom ext_ops_pkg.ops.fast_kernel import VALUE\n"
        )
        installed_top = box.install(
            _patch(box, "top-ext-import", base_hash, top_source, targets=())
        )
        assert installed_top["code"] == "ok", installed_top["details"]
        check_top = box.check("video_sync", {"prompt": "ext-top", "witness_policy": "all_ranks"})
        assert check_top["code"] == "ok"
        assert check_top["details"]["witnesses"][TARGET]["ranks_hit"] == [0, 1]
        assert box.uninstall()["code"] == "ok"
    finally:
        assert box.close()


def test_two_rank_stage_patches_witnesses_and_rolls_back(tmp_path: Path):
    lab, box = _launch(tmp_path, num_gpus=2)
    try:
        workers = lab.startup["workers"]
        assert [worker["rank"] for worker in workers] == [0, 1]
        assert [worker["device"] for worker in workers] == ["npu:0", "npu:1"]
        assert len({worker["pid"] for worker in workers}) == 2

        src = box.source(MODULE)
        assert src["code"] == "ok"
        assert sorted(src["details"]["participants"]) == ["stage0/rank0", "stage0/rank1"]
        parent_source = src["details"]["source"]
        base_hash = src["details"]["source_hash"]

        base_artifact = tmp_path / "two-base.mp4"
        base_check = box.check(
            "video_sync",
            {
                "prompt": "Ori in snowy forest",
                "fields": {"seed": 1101, "num_inference_steps": 4},
                "artifact_path": str(base_artifact),
            },
        )
        assert base_check["code"] == "ok"
        base_payload = _parse_fake_mp4(base_artifact.read_bytes())

        patched = parent_source.replace(
            "return xt + sigma_t * v", "return xt + sigma_t * v + 0.5"
        )
        installed = box.install(_patch(box, "p-two", base_hash, patched))
        assert installed["code"] == "ok"
        assert installed["details"]["drain_window"]["idle_synced_ranks"] == [0, 1]
        participants = installed["details"]["participants"]
        assert sorted(participants) == ["stage0/rank0", "stage0/rank1"]
        assert all(item["code"] == "ok" for item in participants.values())
        assert len({item["pid"] for item in participants.values()}) == 2

        patched_artifact = tmp_path / "two-patched.mp4"
        patched_check = box.check(
            "video_sync",
            {
                "prompt": "Ori in snowy forest",
                "fields": {"seed": 1101, "num_inference_steps": 4},
                "artifact_path": str(patched_artifact),
                "witness_policy": "all_ranks",
            },
        )
        assert patched_check["code"] == "ok"
        witness = patched_check["details"]["witnesses"][TARGET]
        assert witness["calls"] == 16
        assert witness["min_calls"] == 8
        assert witness["ranks_hit"] == [0, 1]
        assert witness["witness_uneven"] is False
        assert witness["policy_satisfied"] is True
        assert _parse_fake_mp4(patched_artifact.read_bytes()) != base_payload

        undone = box.uninstall()
        assert undone["code"] == "ok"
        assert sorted(undone["details"]["participants"]) == ["stage0/rank0", "stage0/rank1"]
        restored_artifact = tmp_path / "two-restored.mp4"
        restored_check = box.check(
            "video_sync",
            {
                "prompt": "Ori in snowy forest",
                "fields": {"seed": 1101, "num_inference_steps": 4},
                "artifact_path": str(restored_artifact),
            },
        )
        assert restored_check["code"] == "ok"
        assert _parse_fake_mp4(restored_artifact.read_bytes()) == base_payload
    finally:
        assert box.close() is True


def test_two_rank_partial_commit_error_rolls_back_and_stays_usable(tmp_path: Path):
    lab, box = _launch(
        tmp_path, num_gpus=2, extra_env={"OMNI_FIXTURE_ROLLBACK_COMMIT_RANK": "1"}
    )
    try:
        src = box.source(MODULE)
        parent_source = src["details"]["source"]
        base_hash = src["details"]["source_hash"]
        parent_code_hash = src["details"]["bindings"]["minimax_h3_rf_v_to_x0"]["code_hash"]

        base_artifact = tmp_path / "rb-base.mp4"
        base_check = box.check(
            "video_sync",
            {
                "prompt": "Ori in snowy forest",
                "fields": {"seed": 1101, "num_inference_steps": 4},
                "artifact_path": str(base_artifact),
            },
        )
        assert base_check["code"] == "ok"
        base_payload = _parse_fake_mp4(base_artifact.read_bytes())

        candidate = parent_source.replace(
            "return xt + sigma_t * v", "return xt + sigma_t * v + 1.25"
        )
        rolled = box.install(_patch(box, "p-rollback-fault", base_hash, candidate))
        assert rolled["code"] == "rolled_back"
        assert rolled["phase"] == "rolled_back"
        assert not box.isolated
        assert sorted(rolled["details"]["participants"]) == ["stage0/rank0", "stage0/rank1"]
        assert rolled["details"]["commit_errors"] == {"stage0/rank1": "worker_error"}

        after_src = box.source(MODULE)
        assert after_src["code"] == "ok"
        assert (
            after_src["details"]["bindings"]["minimax_h3_rf_v_to_x0"]["code_hash"]
            == parent_code_hash
        )

        after_artifact = tmp_path / "rb-after.mp4"
        after_check = box.check(
            "video_sync",
            {
                "prompt": "Ori in snowy forest",
                "fields": {"seed": 1101, "num_inference_steps": 4},
                "artifact_path": str(after_artifact),
                "witness_policy": "all_ranks",
            },
        )
        assert after_check["code"] == "ok"
        assert _parse_fake_mp4(after_artifact.read_bytes()) == base_payload
        assert after_check["details"]["witnesses"][TARGET]["ranks_hit"] == [0, 1]

        followup = box.install(_patch(box, "p-after-rollback", base_hash, candidate))
        assert followup["code"] == "ok"
    finally:
        assert box.close() is True


def test_two_rank_partial_commit_failure_isolates_and_recovers(tmp_path: Path):
    lab, box = _launch(
        tmp_path, num_gpus=2, extra_env={"OMNI_FIXTURE_FAIL_COMMIT_RANK": "1"}
    )
    try:
        src = box.source(MODULE)
        parent_source = src["details"]["source"]
        base_hash = src["details"]["source_hash"]
        candidate = parent_source.replace(
            "return xt + sigma_t * v", "return xt + sigma_t * v + 2.0"
        )
        failed = box.install(_patch(box, "p-partial", base_hash, candidate))
        assert failed["code"] == "in_doubt"
        assert box.isolated is True

        status, _, _ = _post_public_video_sync(lab, {"prompt": "after-isolation"})
        assert status == 503

        lab.config = VllmOmniConfig(**{**lab.config.to_dict(), "env": {}})
        respawned = box.reset("respawn")
        assert respawned["code"] == "ok"
        assert not box.isolated
        recovered = box.check("video_sync", {"prompt": "after-respawn"})
        assert recovered["code"] == "ok"
        witness = recovered["details"]["witnesses"][TARGET]
        assert witness["calls"] == 16
        assert witness["ranks_hit"] == [0, 1]
    finally:
        assert box.close() is True
