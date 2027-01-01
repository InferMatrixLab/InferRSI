"""Collect one unscored first-token request on the packaged Ascend Box."""

from __future__ import annotations

import csv
import json
import os
import runpy
import shutil
import subprocess
import time
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

from ...profiler.capture import validate_trace_directory
from ...profiler.search_evidence import MSPROF_PD_DECODE, worker_statistics
from ...records.artifact_primitives import sha256
from ...records.atomic_json import atomic_write_json, durable_write_json
from ...records.optimization_log import read_regular
from ...records.service_io import safe_path
from .._ordinary import validate_frozen_files
from .packaged_ascend import NativePDRound, NativeRound, _cold_devices, _lease_devices


def _clock_offset():
    """Bracket the epoch offset of the replay's process-wide Linux monotonic clock."""
    left = time.perf_counter_ns()
    epoch = time.time_ns()
    right = time.perf_counter_ns()
    return epoch - right, epoch - left


def _ttft_window(record, started, stopped, before, after):
    # The task records perf_counter_ns. CANN exports decimal epoch microseconds.
    # A wall-clock step between samples invalidates the common offset.
    low, high = max(before[0], after[0]), min(before[1], after[1])
    dispatch = record["dispatch_ns"]
    first = record["first_token_ns"]
    last = record["last_token_ns"]
    if (low > high or any(type(v) is not int for v in (dispatch, first, last))
            or not started <= dispatch < first <= last <= stopped):
        raise ValueError("Missing or unaligned TTFT window")
    return {"dispatch_ns": dispatch, "first_token_ns": first,
            "epoch_offset_ns": (low + high) // 2, "offset_range_ns": high - low}


def _take_traces(source, target):
    """Separate the worker CANN directories from framework metadata before export."""
    workers = {}
    seen_devices = set()
    for path in source.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Invalid Box profile output")
    for worker in source.iterdir():
        if not worker.is_dir() or not worker.name.endswith("_ascend_pt"):
            raise ValueError("Unexpected Ascend profiler output")
        captures = list(worker.glob("PROF_*"))
        if len(captures) != 1 or not captures[0].is_dir():
            raise ValueError("Expected one CANN capture per worker")
        capture = captures[0]
        devices = list(capture.glob("device_*"))
        if len(devices) != 1 or not devices[0].is_dir():
            raise ValueError("Expected one device per CANN capture")
        device = int(devices[0].name.removeprefix("device_"))
        info = json.loads(read_regular(devices[0] / f"info.json.{device}", 65536))
        if device in seen_devices or int(info["devices"]) != device:
            raise ValueError("Duplicate or inconsistent CANN device")
        seen_devices.add(device)
        destination = target / capture.name
        if destination.exists():
            raise ValueError("Duplicate CANN capture")
        workers[destination] = (device, int(info["pid"]))
        capture.rename(destination)
    return workers


def _matches_workers(captures, workers):
    """Keep every PID paired with its own logical or mapped physical device."""
    logical = {int(w["device"].removeprefix("npu:")): w["pid"] for w in workers}
    observed = dict(captures.values())
    if len(observed) != len(workers) or len(logical) != len(workers):
        return False
    if logical.keys() == observed.keys():
        return logical == observed
    # In a container CANN may export physical IDs while torch reports local ones.
    if set(logical) != set(range(len(workers))):
        return False
    leases = _lease_devices(len(workers), {})
    physical = {int(d.removeprefix("npu-")): logical[i] for i, d in enumerate(leases)}
    return physical == observed


@contextmanager
def _capture(traces, bounds, proxy, stage, end):
    receipt = proxy.profile_start(stage, end)
    try:
        bounds.update(started=time.perf_counter_ns(), before=_clock_offset())
        yield
    finally:
        bounds.update(after=_clock_offset(), stopped=time.perf_counter_ns())
        proxy.profile_stop(stage, end)
        source = validate_trace_directory(proxy.directory, receipt["trace_directory"])
        bounds["workers"] = _take_traces(source, traces)
        if not proxy.profile_drain(stage, end)["drained"]:
            raise ValueError("Unconfirmed Box profile drain")


def run(directory, plan, binding, command, traces, tool):
    """Run the frozen task with the same parent, admission and rollback as a round."""
    root = directory.parents[1]
    frozen = root / "frozen"
    settings = plan["evaluation_settings"]
    validate_frozen_files(frozen, plan["frozen_files"])
    validate_frozen_files(Path(settings["prepared"]), settings["prepared_files"])
    candidate = directory / plan["candidate_name"]
    if sha256(candidate) != binding["source_sha256"]:
        raise ValueError("Profile candidate differs from the retained input")
    deadline, *args = command
    pending = {
        "kind": "diagnostic", "path": directory.relative_to(root).as_posix(),
        "attempt_id": directory.name, "candidate_sha256": binding["source_sha256"],
        "async_round": False, "evaluation_deadline": float(deadline),
    }
    bounds = {}

    box = NativeRound(root, directory, plan, pending, capture=partial(_capture, traces, bounds))
    task = runpy.run_path(str(frozen / "benchmark.py"), init_globals={"task_box": box})
    if task["main"](args):
        return {"available": False, "reason": "replay_failed"}
    proof = json.loads(read_regular(directory / "box-execution.json", 4 << 20))
    output = directory / "measurement"
    protocol = runpy.run_path(str(frozen / "optimization.py"))
    verified = protocol["evaluate_measurement"](
        output, candidate, settings, proof=proof, diagnostic=True,
    )
    if verified["status"] != "profiled":
        raise ValueError("Unverified single-token diagnostic")
    record = json.loads(read_regular(safe_path(output, "candidate/profile.json"), 65536))
    workers = bounds.pop("workers")
    if (len(workers) != verified["devices"]
            or not _matches_workers(workers, proof["routes"][-1]["workers"])):
        return {"available": False, "reason": "incomplete_device_coverage"}
    devices = {path: device for path, (device, _) in workers.items()}
    window = _ttft_window(record, **bounds)
    try:
        subprocess.run([tool, "--export=on", "--type=all", f"--output={traces}"], check=True)
        result, details = worker_statistics(traces, devices, window)
        if details is not None:
            atomic_write_json(directory / "ttft-operators.json", details)
        return result
    except subprocess.CalledProcessError:
        return {"available": False, "reason": "profile_export_failed"}
    except (ValueError, OSError, csv.Error):
        return {"available": False, "reason": "operator_timing_unavailable"}


def _matches_pd_decode_devices(observed_devices, decode_rt_devices, env=None):
    """Accept rank-local, allocated RT, or verified physical Decode device IDs only."""
    if not decode_rt_devices or len(observed_devices) != len(decode_rt_devices):
        return False
    allowed = [set(range(len(decode_rt_devices))), set(decode_rt_devices)]
    env_map = os.environ if env is None else env
    vis_raw = (env_map.get("ASCEND_VISIBLE_DEVICES") or "").strip()
    if vis_raw:
        tokens = [tok.strip() for tok in vis_raw.split(",") if tok.strip()]
        if tokens and all(tok.isdigit() for tok in tokens):
            visible = [int(tok) for tok in tokens]
            if all(0 <= idx < len(visible) for idx in decode_rt_devices):
                allowed.append({visible[idx] for idx in decode_rt_devices})
    return observed_devices in allowed


def _matches_pd_decode_workers(captures, workers, decode_rt_devices, env=None):
    decode_workers = [w for w in workers if w.get("side") == "decode"]
    if len(captures) != len(decode_workers) or not decode_workers:
        return False
    observed_by_pid = {pid: dev for dev, pid in captures.values()}
    expected_by_pid = {w["pid"]: w for w in decode_workers}
    if len(observed_by_pid) != len(decode_workers) or set(observed_by_pid) != set(expected_by_pid):
        return False
    if len(decode_rt_devices) != len(decode_workers) or any(
        type(w.get("rank")) is not int or not 0 <= w["rank"] < len(decode_rt_devices)
        for w in decode_workers
    ):
        return False
    observed_devices = set(observed_by_pid.values())
    if not _matches_pd_decode_devices(observed_devices, decode_rt_devices, env=env):
        return False
    logical_by_pid = {
        w["pid"]: int(w["device"].removeprefix("npu:")) for w in decode_workers
    }
    if observed_devices == set(logical_by_pid.values()):
        return observed_by_pid == logical_by_pid
    rt_by_pid = {w["pid"]: decode_rt_devices[w["rank"]] for w in decode_workers}
    if observed_devices == set(rt_by_pid.values()):
        return observed_by_pid == rt_by_pid
    env_map = os.environ if env is None else env
    vis_raw = (env_map.get("ASCEND_VISIBLE_DEVICES") or "").strip()
    if vis_raw:
        tokens = [tok.strip() for tok in vis_raw.split(",") if tok.strip()]
        if tokens and all(tok.isdigit() for tok in tokens):
            visible = [int(tok) for tok in tokens]
            if all(0 <= idx < len(visible) for idx in decode_rt_devices):
                physical_by_pid = {
                    w["pid"]: visible[decode_rt_devices[w["rank"]]]
                    for w in decode_workers
                }
                if observed_devices == set(physical_by_pid.values()):
                    return observed_by_pid == physical_by_pid
    return False


def run_pd_decode_box(directory, plan, binding, command, traces, tool):
    """Run one unscored 1P1D Decode diagnostic cohort on the resident PD Box with cold fallback."""
    root = directory.parents[1]
    frozen = root / "frozen"
    settings = plan["evaluation_settings"]
    validate_frozen_files(frozen, plan["frozen_files"])
    validate_frozen_files(Path(settings["prepared"]), settings["prepared_files"])
    candidate = directory / plan["candidate_name"]
    if sha256(candidate) != binding["source_sha256"]:
        raise ValueError("Profile candidate differs from the retained input")
    if (
        os.environ.get("INFERRSI_BOX_LEASE_DIR")
        and "task.json" in settings.get("prepared_files", {})
        and "policy.json" in settings.get("prepared_files", {})
    ):
        _cold_devices(settings)
    raw_traces = directory / "raw-traces"
    if raw_traces.exists() or raw_traces.is_symlink():
        raise ValueError("Diagnostic raw trace directory already exists")
    deadline, *args = command
    pending = {
        "kind": "diagnostic",
        "path": directory.relative_to(root).as_posix(),
        "attempt_id": directory.name,
        "candidate_sha256": binding["source_sha256"],
        "async_round": False,
        "evaluation_deadline": float(deadline),
    }
    bounds = {}
    with ExitStack() as stack:
        box = NativePDRound(
            root, directory, plan, pending, trial_stack=stack,
            capture=partial(_capture, traces, bounds),
        )
        task = runpy.run_path(str(frozen / "benchmark.py"), init_globals={"task_box": box})
        rc = task["main"]([
            *args, "--diagnostic-profile", "--profile-trace-dir", str(raw_traces),
        ])
    if rc == 86:
        raise RuntimeError("Unconfirmed 1P1D diagnostic cleanup")
    if rc != 0:
        if raw_traces.is_dir() and not raw_traces.is_symlink():
            shutil.rmtree(raw_traces, ignore_errors=True)
        return {"available": False, "reason": "replay_failed"}

    proof = json.loads(read_regular(directory / "box-execution.json", 4 << 20))
    output = directory / "measurement"
    protocol = runpy.run_path(str(frozen / "optimization.py"))
    verified = protocol["evaluate_measurement"](
        output, candidate, settings, proof=proof, diagnostic=True,
    )
    if verified.get("status") != "profiled":
        raise ValueError("Unverified PD Decode diagnostic")
    expected_devices = verified["decode_devices"]
    decode_rt_devices = verified.get("decode_rt_devices") or []
    if proof["mode"] in ("hot_patch", "reference", "cold_restart"):
        if raw_traces.is_dir() and not raw_traces.is_symlink():
            shutil.rmtree(raw_traces, ignore_errors=True)
        workers = bounds.pop("workers", None)
        if not workers or not _matches_pd_decode_workers(
            workers, proof["routes"][-1]["workers"], decode_rt_devices,
        ):
            return {"available": False, "reason": "incomplete_device_coverage"}
    else:
        if raw_traces.is_symlink() or not raw_traces.is_dir():
            return {"available": False, "reason": "incomplete_device_coverage"}
        try:
            workers = _take_traces(raw_traces, traces)
        except (ValueError, OSError):
            return {"available": False, "reason": "incomplete_device_coverage"}
        finally:
            if raw_traces.is_dir() and not raw_traces.is_symlink():
                shutil.rmtree(raw_traces, ignore_errors=True)
        pids = [pid for _, pid in workers.values()]
        observed_devices = {device for device, _ in workers.values()}
        if (
            len(workers) != expected_devices
            or len(set(pids)) != len(workers)
            or any(pid <= 0 for pid in pids)
            or not _matches_pd_decode_devices(observed_devices, decode_rt_devices)
        ):
            return {"available": False, "reason": "incomplete_device_coverage"}
    devices = {path: device for path, (device, _) in workers.items()}
    window = verified["window"]
    try:
        subprocess.run([tool, "--export=on", "--type=all", f"--output={traces}"], check=True)
        result, details = worker_statistics(
            traces,
            devices,
            window,
            decoder=MSPROF_PD_DECODE,
            require_communication=expected_devices > 1,
        )
        if details is not None:
            atomic_write_json(directory / "decode-operators.json", details)
        return result
    except subprocess.CalledProcessError:
        return {"available": False, "reason": "profile_export_failed"}
    except (ValueError, OSError, csv.Error):
        return {"available": False, "reason": "operator_timing_unavailable"}


def run_pd_decode(directory, plan, binding, command, traces, tool):
    """Run one unscored 1P1D Decode diagnostic cohort and export Decode-span CANN timings."""
    root = directory.parents[1]
    frozen = root / "frozen"
    settings = plan["evaluation_settings"]
    validate_frozen_files(frozen, plan["frozen_files"])
    validate_frozen_files(Path(settings["prepared"]), settings["prepared_files"])
    candidate = directory / plan["candidate_name"]
    if sha256(candidate) != binding["source_sha256"]:
        raise ValueError("Profile candidate differs from the retained input")
    if (
        os.environ.get("INFERRSI_BOX_LEASE_DIR")
        and "task.json" in settings.get("prepared_files", {})
        and "policy.json" in settings.get("prepared_files", {})
    ):
        _cold_devices(settings)
    raw_traces = directory / "raw-traces"
    if raw_traces.exists() or raw_traces.is_symlink():
        raise ValueError("Diagnostic raw trace directory already exists")
    cleanup_marker = directory / "pd-cleanup-inflight.json"
    if cleanup_marker.exists() or cleanup_marker.is_symlink():
        raise ValueError("Unconfirmed prior 1P1D diagnostic cleanup")
    durable_write_json(
        cleanup_marker,
        {"mode": "diagnostic", "candidate_sha256": binding["source_sha256"]},
        exclusive=True,
    )
    task = runpy.run_path(str(frozen / "benchmark.py"))
    try:
        rc = task["main"]([
            *command, "--diagnostic-profile", "--profile-trace-dir", str(raw_traces),
        ])
    except Exception:
        cleanup_marker.unlink()
        if raw_traces.is_dir() and not raw_traces.is_symlink():
            shutil.rmtree(raw_traces, ignore_errors=True)
        return {"available": False, "reason": "replay_failed"}
    if rc == 86:
        raise RuntimeError("Unconfirmed 1P1D diagnostic cleanup")
    output = directory / "measurement"
    if rc == 0:
        receipt_path = output / "checkout-receipt.json"
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise RuntimeError("Missing checkout receipt to confirm 1P1D diagnostic cleanup")
        receipt = json.loads(read_regular(receipt_path, 1 << 20))
        if receipt.get("cleanup_confirmed") is not True or receipt.get("launcher_exit_code") != 0:
            raise RuntimeError("Unconfirmed 1P1D diagnostic cleanup in checkout receipt")
        cleanup_marker.unlink()
    elif rc in (2, 3):
        cleanup_marker.unlink()
        if raw_traces.is_dir() and not raw_traces.is_symlink():
            shutil.rmtree(raw_traces, ignore_errors=True)
        return {"available": False, "reason": "replay_failed"}
    else:
        raise RuntimeError(f"Unconfirmed 1P1D diagnostic cleanup after exit {rc}")
    protocol = runpy.run_path(str(frozen / "optimization.py"))
    verified = protocol["evaluate_measurement"](output, candidate, settings, diagnostic=True)
    if verified.get("status") != "profiled":
        raise ValueError("Unverified PD Decode diagnostic")
    if raw_traces.is_symlink() or not raw_traces.is_dir():
        return {"available": False, "reason": "incomplete_device_coverage"}
    try:
        workers = _take_traces(raw_traces, traces)
    except (ValueError, OSError):
        return {"available": False, "reason": "incomplete_device_coverage"}
    finally:
        if raw_traces.is_dir() and not raw_traces.is_symlink():
            shutil.rmtree(raw_traces, ignore_errors=True)
    expected_devices = verified["decode_devices"]
    decode_rt_devices = verified.get("decode_rt_devices") or []
    pids = [pid for _, pid in workers.values()]
    observed_devices = {device for device, _ in workers.values()}
    if (len(workers) != expected_devices
            or len(set(pids)) != len(workers)
            or any(pid <= 0 for pid in pids)
            or not _matches_pd_decode_devices(observed_devices, decode_rt_devices)):
        return {"available": False, "reason": "incomplete_device_coverage"}
    devices = {path: device for path, (device, _) in workers.items()}
    window = verified["window"]
    try:
        subprocess.run([tool, "--export=on", "--type=all", f"--output={traces}"], check=True)
        result, details = worker_statistics(
            traces,
            devices,
            window,
            decoder=MSPROF_PD_DECODE,
            require_communication=expected_devices > 1,
        )
        if details is not None:
            atomic_write_json(directory / "decode-operators.json", details)
        return result
    except subprocess.CalledProcessError:
        return {"available": False, "reason": "profile_export_failed"}
    except (ValueError, OSError, csv.Error):
        return {"available": False, "reason": "operator_timing_unavailable"}
