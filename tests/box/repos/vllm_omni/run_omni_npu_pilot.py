"""Ascend 910B1 pilot runner for #937 (vLLM-Omni MiniMax-H3 Base T2VA).

Executes six independent arms inside an isolated single-NPU container against
the frozen MiniMax-H3 FL2VA checkpoint and records machine-verifiable receipts:
- ``cold-parent-1`` / ``cold-parent-2``: derive the frozen ``ParityRule``. The
  CUDA acceptance contract of #1138 requires four independent cold parents, so
  ``--arm`` accepts any ``cold-parent-N`` with N >= 1 and runs it through the
  same cold-arm path, topology and witness policy; the auditor's own minimum
  stays at two so the Ascend archive replays unchanged.
- ``hot``: parent baseline, async ``POST /v1/videos`` 404 check, mandatory
  in-process no-op ``install`` -> ``uninstall`` attribution control, visible
  perturbation ``install`` -> ``check`` -> ``reset("state")`` -> ``uninstall``
  -> ``check``, in-flight ``/v1/videos/sync`` drain with active concurrent 503
  probe inside ``drain_window``, and recoverable target refusal
- ``cold-candidate``: independent cold start with the visible perturbation source
  written over the registered DiT target module on disk (``--mount-visible-source``)
  and restored afterwards; the arm refuses to run if the registered source is not
  the visible variant
- ``graph-refusal``: ``enforce_eager=False`` startup fails closed with
  ``restart_required`` and clean teardown
- ``fault-isolation``: drain timeout isolates public traffic (HTTP ``503``)
  until verified ``reset("respawn")`` and ``domain_empty`` cleanup

Every arm records the backend and the frozen parallel topology it was launched
with. Each ``video_sync`` qualification check asks for
``witness_policy="all_ranks"`` and then requires the merged on-path coverage to
span every expected rank; the zero-hit ``models`` control stays on the default
policy.

An ``--use-hsdp`` arm must declare its mesh explicitly: it refuses to start
without ``--hsdp-shard-size``, and it refuses a ``hsdp_shard_size x
hsdp_replicate_size`` product that does not fill ``num_gpus``. The offline
auditor derives every rank's expected ``(shard, replicate)`` group from the
recorded shard size, so a factor the runner leaves to the pinned upstream
config would make a correct bundle fail its own audit. The recorded topology is
read back from the ``engine_args`` the launcher actually received.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Callable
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
# The one-line perturbation ``_make_visible_source`` writes into the parent source;
# ``cold-candidate`` refuses to run unless the registered source carries it.
VISIBLE_PERTURBATION = "x0 = xt + sigma_t * v * 1.15"

# Every independent cold-parent baseline is an arm of its own; the CUDA contract
# of #1138 needs four of them, so the arm name is open-ended in N.
_COLD_PARENT_ARM = re.compile(r"cold-parent-([1-9][0-9]*)")
FIXED_ARMS = ("cold-candidate", "hot", "graph-refusal", "fault-isolation")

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
    """Accept a fixed arm name or any ``cold-parent-N`` with N >= 1."""
    if value in FIXED_ARMS or _COLD_PARENT_ARM.fullmatch(value):
        return value
    raise argparse.ArgumentTypeError(
        f"unknown arm {value!r}: expected cold-parent-N (N >= 1) or one of "
        + ", ".join(FIXED_ARMS)
    )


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
    if needle not in parent_source:
        raise RuntimeError(f"Expected anchor {needle!r} not found")
    return parent_source.replace(needle, VISIBLE_PERTURBATION, 1)


def _resolve_module_file(module: str) -> Path:
    """Resolve the on-disk source file of ``module`` in this runner process."""
    from importlib.util import find_spec

    try:
        spec = find_spec(module)
    except ImportError as exc:
        raise RuntimeError(
            f"cannot resolve module {module!r} for the visible-source mount: {exc}"
        ) from exc
    origin = getattr(spec, "origin", None)
    if not origin or origin in {"built-in", "frozen"}:
        raise RuntimeError(f"module {module!r} has no on-disk source file (origin={origin!r})")
    path = Path(origin)
    if not path.is_file():
        raise RuntimeError(f"module {module!r} resolved to {path}, which is not a file")
    return path


def _leftover_backup_error(path: Path, backup: Path, *, refused: str) -> RuntimeError:
    """Name the leftover parent backup and the repair an operator has to do.

    The backup is the only copy of the parent, but a run that died while writing
    it leaves a partial file behind, so the operator cannot be told to trust it.
    """
    return RuntimeError(
        f"{refused}: a leftover parent backup {backup} already exists, so an earlier "
        f"visible-source mount did not finish and the installed module {path} is not known to "
        f"be the original. That backup is not proven complete either, because the earlier run "
        f"may have been interrupted while writing it. Restore {path} from a trusted copy of "
        f"the package, then delete {backup} before running again."
    )


def _require_no_leftover_parent_backup(arm_name: str, module: str = TARGET_MODULE) -> None:
    """Refuse to start an arm while an earlier mount left its parent backup behind.

    A backup that outlives its mount means the installed module was never proven
    restored, so it may still carry the candidate source. A ``cold-parent-*`` arm
    would then record the candidate as the parent and every parity rule derived
    from it would be wrong, and the offline auditor only compares the digests the
    arms recorded, so nothing downstream would notice.
    """
    path = _resolve_module_file(module)
    backup = path.with_name(path.name + ".inferrsi-parent-backup")
    if backup.exists():
        raise _leftover_backup_error(path, backup, refused=f"{arm_name} refused to start")


def _mount_visible_source(path: Path, record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Overwrite the on-disk target module with the visible perturbation variant.

    The parent is read and written as bytes, so the round trip cannot normalize a
    line ending the file already carried. Those exact bytes are kept in a sibling
    backup file, so an interrupted arm can still be repaired by hand.

    The backup is created exclusively. A backup that already exists means an
    earlier mount never restored, so the installed module is no longer the
    original; this mount must refuse rather than read that module as the parent
    and overwrite the only copy of the original.

    A module that already carries the visible perturbation is not the parent, and
    the anchor is a prefix of the perturbation, so this mount refuses before it
    creates a backup or writes the target.

    ``record`` lets a caller hand in the dictionary its cleanup scope already
    holds. The backup path and the pre-mount digest are written into it in one
    step as soon as the backup is complete, which is before the first target
    write, so that scope can put the parent back even when a cancellation lands
    while this function hands control back to it.

    Once the backup exists this mount owns the installed module. Every step after
    it can leave the target truncated or carrying the candidate, so any failure
    from here on puts the parent bytes back and proves the digest before it
    propagates.
    """
    if record is None:
        record = {}
    parent_bytes = path.read_bytes()
    # The candidate is derived from the exact bytes, so the mounted module differs
    # from the parent by the perturbation line alone. The record keeps the
    # text-mode form ``box.source()`` reports, which is what the parent-identity
    # guard compares the registered source against.
    parent_source = path.read_text(encoding="utf-8")
    backup = path.with_name(path.name + ".inferrsi-parent-backup")
    # The anchor ``_make_visible_source`` replaces is a prefix of the perturbation
    # itself, so mounting a module that already carries it would write the
    # perturbation a second time and the cold arm would measure a different
    # candidate than the hot arm. Refuse while nothing has been created or
    # written. A leftover backup is the more severe state and keeps its own
    # refusal below, because that module is not known to be the original either.
    if VISIBLE_PERTURBATION in parent_source and not backup.exists():
        raise RuntimeError(
            f"visible-source mount refused: the on-disk module {path} already contains the "
            f"visible perturbation {VISIBLE_PERTURBATION!r}, so it is not the parent source and "
            "mounting it again would apply the perturbation a second time; the module was left "
            f"untouched and no backup was created at {backup}. Run the arm against this "
            "pre-mounted module without --mount-visible-source, or restore the parent source "
            f"in {path} before running it again."
        )
    visible_source = _make_visible_source(parent_bytes.decode("utf-8"))
    visible_bytes = visible_source.encode("utf-8")
    try:
        with backup.open("xb") as fh:
            fh.write(parent_bytes)
    except FileExistsError as exc:
        raise _leftover_backup_error(path, backup, refused="visible-source mount refused") from exc
    # The backup now holds the parent bytes, so the mount is restorable from here
    # on. Publish the backup path and the pre-mount digest in a single update
    # before the target is touched: a cleanup scope opened around this call can
    # then put the parent back even if the target write, or the handoff back to
    # that scope, is cancelled.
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
    # A cancellation and an interpreter exit are ``BaseException`` without being
    # ``Exception``, so this clause has to be the wider one or a Ctrl-C here
    # leaves the candidate installed with no ``finally`` to undo it.
    try:
        path.write_bytes(visible_bytes)
        record["mounted_sha256"] = _sha256_file(path)
        if record["mounted_sha256"] != hashlib.sha256(visible_bytes).hexdigest():
            raise RuntimeError(
                f"visible-source mount wrote {path} but its digest "
                f"{record['mounted_sha256']} is not the digest of the visible source"
            )
    except BaseException as exc:
        _restore_after_failed_mount(record, exc)
    return record


def _restore_visible_source(record: dict[str, Any]) -> dict[str, Any]:
    """Put the parent bytes back and prove the on-disk digest matches the pre-mount one."""
    path = Path(record["module_path"])
    backup = Path(record["backup_path"])
    path.write_bytes(backup.read_bytes())
    restored = _sha256_file(path)
    if restored != record["parent_sha256"]:
        raise RuntimeError(
            f"visible-source restore failed: {path} digest {restored} != pre-mount "
            f"{record['parent_sha256']}; the parent bytes are still in {backup}"
        )
    backup.unlink()
    return {"restored_sha256": restored, "restore_verified": True}


def _restore_after_failed_mount(record: dict[str, Any], cause: BaseException) -> None:
    """Put the parent bytes back after a mount that could not finish, then raise.

    A mount that fails while it writes the target, or while it checks what it
    wrote, leaves the installed module truncated or carrying the candidate. The
    restore is proven against the pre-mount digest; when it cannot be proven the
    backup is kept and the error names the state the module is in.

    A cancellation or an interpreter exit is a ``BaseException`` that is not an
    ``Exception``, so it must not be turned into the wrapping ``RuntimeError``:
    once the parent is back and proven, the original interruption propagates
    unchanged.
    """
    path = Path(record["module_path"])
    backup = Path(record["backup_path"])
    try:
        record.update(_restore_visible_source(record))
    except Exception as restore_exc:
        raise RuntimeError(
            f"visible-source mount failed ({cause}) and the restore could not be proven "
            f"({restore_exc}); {path} is in an unknown state and the parent backup {backup} "
            "was kept"
        ) from restore_exc
    if not isinstance(cause, Exception):
        raise cause
    raise RuntimeError(
        f"visible-source mount failed ({cause}); {path} was restored to the pre-mount parent "
        f"and verified against digest {record['parent_sha256']}"
    ) from cause


@contextmanager
def _visible_source_mount(enabled: bool, *, module: str = TARGET_MODULE):
    """Mount the visible source over the registered target module for one cold start.

    The restore runs in ``finally``, so a failed launch, check or teardown still
    leaves the installed package byte-identical to the parent.

    The scope is opened before the mount touches the target and stays open
    through ``yield``. The mount publishes the backup path and the pre-mount
    digest into this record before the first target write, so the ``finally``
    can put the parent back even when a cancellation lands after the candidate
    digest was proven and before the ``with`` body runs - the window that used
    to sit between ``_mount_visible_source`` returning and this ``try`` being
    entered.

    A mount that failed inside its own handler already restored and proved the
    parent, so ``restore_verified`` is set and there is nothing left for this
    scope to do. Any other mount that published ``backup_path`` left the target
    carrying the candidate, so this scope restores it - whether or not the
    backup is still on disk. A backup that vanished after a successful mount
    holds the only copy of the parent, so the restore cannot be attempted and
    the cleanup fails naming the module it could not put back.
    """
    record: dict[str, Any] = {"visible_source_mounted": False, "module": module}
    if not enabled:
        yield record
        return
    try:
        _mount_visible_source(_resolve_module_file(module), record)
        yield record
    finally:
        # ``backup_path`` is published only once the backup holds the parent
        # bytes, so its absence means the mount refused and this scope never
        # owned the installation; it must not touch it. ``restore_verified`` is
        # the only proof that the parent is already back, so a mount that undid
        # itself is not restored twice.
        if record.get("backup_path") and not record.get("restore_verified"):
            path = Path(record["module_path"])
            backup = Path(record["backup_path"])
            if not backup.exists():
                raise RuntimeError(
                    f"visible-source cleanup failed: the parent backup {backup} is gone, so "
                    f"the parent bytes of {module} at {path} cannot be put back; {path} is not "
                    "proven to be the parent and may still carry the visible perturbation. "
                    f"Restore {path} from a trusted copy of the package before running again."
                )
            record.update(_restore_visible_source(record))


def _require_visible_source(
    source: str, *, arm_name: str, parent_source: str | None = None
) -> None:
    """Fail unless the registered source really is the visible perturbation variant.

    Without this guard a ``cold-candidate`` arm that never mounted the visible
    source silently records a parent-identical source and a parent-identical
    ``code_hash``, which the offline auditor then rejects as a bundle defect.
    """
    if VISIBLE_PERTURBATION not in source:
        raise RuntimeError(
            f"{arm_name}: registered source of {TARGET_MODULE} does not contain the visible "
            f"perturbation {VISIBLE_PERTURBATION!r}; the visible source was not mounted over "
            "the on-disk module before this cold start"
        )
    if parent_source is not None and source == parent_source:
        raise RuntimeError(
            f"{arm_name}: registered source of {TARGET_MODULE} is byte-identical to the "
            "on-disk parent source"
        )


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


def _inflight_lease_held(lock_path: Path) -> bool:
    """Report whether a public request currently holds an admission lease.

    ``Admission.admit`` in ``src/inferrsi/box/repos/vllm_omni/admission.py`` keeps a
    shared non-blocking ``flock`` on ``<gate directory>/gate.lock`` for the whole
    ASGI call of an admitted request, so a non-blocking exclusive attempt from this
    process fails exactly while such a lease is held. The attempt holds the lock
    only for the duration of this call, because closing the descriptor releases it.

    A probe that wins the race against a request that is still entering the
    middleware can make that request's own ``admit`` fail, which answers it with
    ``503``; the caller therefore stops probing at the first observed lease and
    fails the arm loudly when no lease is ever seen.
    """
    from fcntl import LOCK_EX, LOCK_NB, flock

    with lock_path.open("rb") as handle:
        try:
            flock(handle, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            return True
        return False


def _wait_for_inflight_lease(
    lock_path: Path,
    *,
    timeout_s: float,
    poll_s: float = 0.02,
    probe: Callable[[Path], bool] = _inflight_lease_held,
    request_done: Callable[[], bool] | None = None,
) -> float:
    """Block until the in-flight public request holds an admission lease.

    Returns the monotonic timestamp at which the lease was observed. It raises
    instead of returning when the request answered before any lease was seen or
    when the deadline expires, so an arm can never record a drain window that had
    no in-flight lease to drain.
    """
    started = monotonic()
    deadline = started + timeout_s
    while True:
        if probe(lock_path):
            return monotonic()
        if request_done is not None and request_done():
            raise RuntimeError(
                "in-flight /v1/videos/sync answered before it was observed holding an "
                f"admission lease on {lock_path} (waited {monotonic() - started:.3f}s); "
                "there is no lease left to drain"
            )
        if monotonic() >= deadline:
            raise RuntimeError(
                f"no in-flight admission lease observed on {lock_path} within {timeout_s}s; "
                "refusing to record a vacuous drain window"
            )
        sleep(poll_s)


def _wait_for_gate_closed(gate_mode: Path, *, timeout_s: float, poll_s: float = 0.05) -> float:
    """Wait until the Box drain closed the admission gate; return the monotonic timestamp."""
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        if gate_mode.is_file() and gate_mode.read_bytes() == b"closed":
            return monotonic()
        sleep(poll_s)
    raise RuntimeError(
        f"admission gate {gate_mode} was not closed by the drain install within {timeout_s}s; "
        "no 503 probe can be recorded inside a drain window"
    )


def _probe_drain_window(
    post: Callable[..., tuple[int, bytes, dict[str, str], float, float]],
    base_url: str,
    fields: dict[str, Any],
    *,
    install_pending: Callable[[], bool],
    timeout_s: float = 30.0,
    window_s: float = 180.0,
    pause_s: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Probe the public route until one ``503`` arrives, and always probe at least once.

    The first probe is attempted even when the drain install has already settled,
    so a drain window can never be recorded with an empty probe list.
    """
    records: list[dict[str, Any]] = []
    first_503: dict[str, Any] | None = None
    deadline = monotonic() + window_s
    while True:
        status, _, _, sent_m, answered_m = post(base_url, fields, timeout_s=timeout_s)
        entry = {"status": status, "sent_monotonic": sent_m, "answered_monotonic": answered_m}
        records.append(entry)
        if status == 503:
            first_503 = entry
            break
        if not install_pending() or monotonic() >= deadline:
            break
        sleep(pause_s)
    return records, first_503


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


def _recorded_topology(
    cfg: VllmOmniConfig,
    *,
    device_prefix: str,
    num_gpus: int,
    ulysses_degree: int,
    ring_degree: int,
    offload_mode: str | None,
) -> dict[str, Any]:
    """Record the mesh this arm really launched with, read back from ``engine_args``.

    The offline auditor derives every rank's expected ``(shard, replicate)``
    group from the recorded ``hsdp_shard_size``, so the record has to be the
    factor the launcher received. A factor the runner never passed into
    ``engine_args`` is resolved inside the worker from the pinned upstream
    config, which this process cannot observe; recording the raw flag instead
    would let the auditor expect a mesh the ranks were never booted with.
    """
    engine_args = cfg.engine_args
    return _frozen_topology(
        device_prefix=device_prefix,
        num_gpus=num_gpus,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        use_hsdp=bool(engine_args.get("use_hsdp", False)),
        hsdp_shard_size=engine_args.get("hsdp_shard_size"),
        hsdp_replicate_size=engine_args.get("hsdp_replicate_size"),
        offload_mode=offload_mode,
    )


def _validate_hsdp_request(
    *,
    num_gpus: int,
    use_hsdp: bool,
    hsdp_shard_size: int | None,
    hsdp_replicate_size: int | None,
) -> None:
    """Refuse an HSDP arm whose frozen mesh is not fully declared.

    ``_parallel_dimension`` in ``graphs.py`` maps an absent shard size to 1, so a
    bundle that records ``hsdp_shard_size: null`` makes the auditor expect
    ``(rank, 0)`` for every rank while the worker groups against the value the
    pinned upstream config resolved. An undeclared factor therefore rejects a
    correct multi-card bundle, and a declared product that does not fill
    ``num_gpus`` only fails after launch as ``restart_required``.
    """
    if not use_hsdp:
        return
    if hsdp_shard_size is None:
        raise ValueError(
            "--use-hsdp requires an explicit --hsdp-shard-size: the offline auditor derives "
            "every rank's expected (shard, replicate) group from the recorded shard size, "
            "and an undeclared factor is resolved inside the worker instead"
        )
    if (
        hsdp_replicate_size is not None
        and hsdp_shard_size * hsdp_replicate_size != num_gpus
    ):
        raise ValueError(
            f"hsdp_shard_size {hsdp_shard_size} x hsdp_replicate_size {hsdp_replicate_size} "
            f"= {hsdp_shard_size * hsdp_replicate_size} does not fill num_gpus {num_gpus}; "
            "the HSDP world size must equal num_gpus"
        )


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
    _validate_hsdp_request(
        num_gpus=num_gpus,
        use_hsdp=use_hsdp,
        hsdp_shard_size=hsdp_shard_size,
        hsdp_replicate_size=hsdp_replicate_size,
    )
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
    mount_visible_source: bool = False,
) -> dict[str, Any]:
    _require_no_leftover_parent_backup(arm_name)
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
    mount_enabled = mount_visible_source and arm_name == "cold-candidate"
    with _visible_source_mount(mount_enabled) as mount_record:
        t0 = monotonic()
        box = Box(lab, timeout=timeout_s)
        startup_s = monotonic() - t0
        try:
            src = box.source(TARGET_MODULE)
            if arm_name == "cold-candidate":
                _require_visible_source(
                    src["details"]["source"],
                    arm_name=arm_name,
                    parent_source=mount_record.get("parent_source"),
                )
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
                "topology": _recorded_topology(
                    cfg,
                    device_prefix=device_prefix,
                    num_gpus=num_gpus,
                    ulysses_degree=ulysses_degree,
                    ring_degree=ring_degree,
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
    mount_record.pop("parent_source", None)
    doc["visible_source_mount"] = mount_record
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
    lease_timeout_s: float = 30.0,
    probe_window_s: float = 180.0,
) -> dict[str, Any]:
    _require_no_leftover_parent_backup("hot")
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
        gate_dir = lab._socket.parent
        gate_mode = gate_dir / "gate.mode"
        gate_lock = gate_dir / "gate.lock"
        with ThreadPoolExecutor(max_workers=3) as pool:
            inflight_admitted_utc = datetime.now(timezone.utc).isoformat()
            inflight_fut = pool.submit(
                _post_public_video_sync, lab.base_url, request_fields, timeout_s=timeout_s
            )
            lease_observed_monotonic = _wait_for_inflight_lease(
                gate_lock,
                timeout_s=lease_timeout_s,
                request_done=inflight_fut.done,
            )
            drain_called_monotonic = monotonic()
            install_fut = pool.submit(
                box.install, _patch(box, "p-drain-vis", base_hash, visible_source)
            )
            gate_closed_monotonic = _wait_for_gate_closed(gate_mode, timeout_s=30.0)

            probe_records, probe_503 = _probe_drain_window(
                _post_public_video_sync,
                lab.base_url,
                {**request_fields, "num_inference_steps": 1},
                install_pending=lambda: not install_fut.done(),
                timeout_s=30.0,
                window_s=probe_window_s,
            )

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
            "inflight_lease_observed_monotonic": lease_observed_monotonic,
            "drain_called_monotonic": drain_called_monotonic,
            "gate_closed_monotonic": gate_closed_monotonic,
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
            "topology": _recorded_topology(
                cfg,
                device_prefix=device_prefix,
                num_gpus=num_gpus,
                ulysses_degree=ulysses_degree,
                ring_degree=ring_degree,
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
    _require_no_leftover_parent_backup("graph-refusal")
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
        "topology": _recorded_topology(
            cfg,
            device_prefix=device_prefix,
            num_gpus=num_gpus,
            ulysses_degree=ulysses_degree,
            ring_degree=ring_degree,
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
    _require_no_leftover_parent_backup("fault-isolation")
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
            "topology": _recorded_topology(
                cfg,
                device_prefix=device_prefix,
                num_gpus=num_gpus,
                ulysses_degree=ulysses_degree,
                ring_degree=ring_degree,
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
        type=_arm_name,
        required=True,
        help=(
            "cold-parent-N (N >= 1; the CUDA contract of #1138 runs four cold parents), "
            "cold-candidate, hot, graph-refusal or fault-isolation"
        ),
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
    parser.add_argument(
        "--hsdp-shard-size",
        type=int,
        default=None,
        help="Ranks per fully sharded group; required with --use-hsdp",
    )
    parser.add_argument(
        "--hsdp-replicate-size",
        type=int,
        default=None,
        help=(
            "Replica groups; when given with --use-hsdp, "
            "hsdp_shard_size x hsdp_replicate_size must equal --num-gpus"
        ),
    )
    parser.add_argument("--offload-mode", default="layer")
    parser.add_argument("--init-timeout", type=int, default=None)
    parser.add_argument("--stage-init-timeout", type=int, default=None)
    parser.add_argument("--drain-seconds", type=float, default=None)
    parser.add_argument(
        "--mount-visible-source",
        action="store_true",
        help=(
            "For --arm cold-candidate only: overwrite the on-disk target module with the "
            "visible perturbation source before the server starts, and restore the parent "
            "bytes after the arm finishes (default: off)"
        ),
    )
    args = parser.parse_args(argv)

    try:
        _validate_hsdp_request(
            num_gpus=args.num_gpus,
            use_hsdp=args.use_hsdp,
            hsdp_shard_size=args.hsdp_shard_size,
            hsdp_replicate_size=args.hsdp_replicate_size,
        )
    except ValueError as exc:
        parser.error(str(exc))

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
    if _COLD_PARENT_ARM.fullmatch(args.arm) or args.arm == "cold-candidate":
        run_cold_arm(
            args.model,
            out,
            args.arm,
            request_fields=req,
            timeout_s=args.timeout,
            mount_visible_source=args.mount_visible_source,
            **topo_kwargs,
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
