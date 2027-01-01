"""A sealed benchmark source tree on the managed vLLM-Ascend Box lifecycle.

Every patch is cumulative against one immutable, independently revalidated base. After
measurement the resident is restored to that base. Selection stays with the task grader.
A candidate that cannot be installed may start once from the session Zygote, but never
becomes the next patch parent merely because it started successfully.
"""
from __future__ import annotations

import argparse
import errno
import json
import os
import runpy
import secrets
import shutil
import subprocess
import tempfile
import time
import urllib.parse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_ascend import (
    DEFAULT_HBM_TOLERANCE_MB,
    discover_ascend_container_devices,
    parse_visible_device_env,
)
from inferrsi.box.repos.vllm_common.pd_lab import DisaggregatedPDLab

from ...records.artifact_primitives import digest, file_lock, sha256
from ...records.box_transactions import AttemptTransactions
from ..device_lease import DeviceLease, resolve_box_lease_dir
from . import box_resident as resident
from .box_search import (
    BoxSearchError,
    PackagedGraphAdapter,
    PackagedPDGraphAdapter,
    _classify_candidate_delta,
)
from .packaged import record, retire

_PD_VISIBLE_ENV = frozenset({
    "ASCEND_RT_VISIBLE_DEVICES",
    "ASCEND_VISIBLE_DEVICES",
    "NPU_VISIBLE_DEVICES",
})
_PD_PROBE_PROMPT = (
    "Count the words in this short deterministic calibration sentence clearly. " * 120
).strip()


def _lease_devices(count, env):
    devices, error = parse_visible_device_env(
        {**os.environ, **env}, container_devices=discover_ascend_container_devices(),
    )
    if error or not devices or len(devices) != count:
        raise ValueError("Cannot establish a unique physical NPU mapping for Box")
    return tuple(f"npu-{n}" for n in devices)


def _parse_pd_device_tokens(raw: str) -> list[str]:
    tokens: list[str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            if len(bounds) != 2 or not (bounds[0].isdigit() and bounds[1].isdigit()):
                raise ValueError(f"Invalid Ascend device range: {raw!r}")
            start, end = int(bounds[0]), int(bounds[1])
            if end < start:
                raise ValueError(f"Invalid Ascend device range: {raw!r}")
            tokens.extend(str(i) for i in range(start, end + 1))
        elif token.isdigit():
            tokens.append(str(int(token)))
        else:
            raise ValueError(f"Invalid Ascend device id: {raw!r}")
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"Duplicate Ascend device id: {raw!r}")
    return tokens


def _resolve_pd_role_physical_devices(
    prefill_count: int,
    decode_count: int,
    *,
    prefill_devices: str | None = None,
    decode_devices: str | None = None,
    env: dict[str, str] | None = None,
    require_rt_visible: bool = False,
) -> tuple[list[int], list[int], tuple[str, ...]]:
    env_map = os.environ if env is None else env
    total = prefill_count + decode_count
    mapped = discover_ascend_container_devices()
    visible, error = parse_visible_device_env(env_map, container_devices=mapped)
    if error or not visible or len(visible) != total:
        raise ValueError("Cannot establish a unique physical NPU mapping for 1P1D")
    rt_raw = (env_map.get("ASCEND_RT_VISIBLE_DEVICES") or "").strip()
    vis_raw = (env_map.get("ASCEND_VISIBLE_DEVICES") or "").strip()
    if rt_raw:
        raw_visible = _parse_pd_device_tokens(rt_raw)
        if len(raw_visible) != len(visible):
            raise ValueError("Cannot establish a unique physical NPU mapping for 1P1D")
    elif require_rt_visible:
        raise ValueError("Cannot establish a unique physical NPU mapping for 1P1D Box")
    else:
        raw_visible = None

    if prefill_devices is not None or decode_devices is not None:
        if not prefill_devices or not decode_devices:
            raise ValueError("Both prefill_devices and decode_devices must be provided")
        p_tokens = _parse_pd_device_tokens(prefill_devices)
        d_tokens = _parse_pd_device_tokens(decode_devices)
    elif raw_visible is not None:
        p_tokens = list(raw_visible[:prefill_count])
        d_tokens = list(raw_visible[prefill_count:])
    elif vis_raw:
        p_tokens = [str(i) for i in range(prefill_count)]
        d_tokens = [str(i) for i in range(prefill_count, total)]
    else:
        raise ValueError("Cannot establish a unique physical NPU mapping for 1P1D")

    if (
        len(p_tokens) != prefill_count
        or len(d_tokens) != decode_count
        or bool(set(p_tokens) & set(d_tokens))
    ):
        raise ValueError("1P1D role devices do not map cleanly to the allocated NPUs")
    if raw_visible is not None and (set(p_tokens) | set(d_tokens)) != set(raw_visible):
        raise ValueError("1P1D role devices do not map cleanly to the allocated NPUs")

    p_phys, p_err = parse_visible_device_env(
        {"ASCEND_RT_VISIBLE_DEVICES": ",".join(p_tokens)},
        container_devices=mapped,
    )
    d_phys, d_err = parse_visible_device_env(
        {"ASCEND_RT_VISIBLE_DEVICES": ",".join(d_tokens)},
        container_devices=mapped,
    )
    if (
        p_err
        or d_err
        or not p_phys
        or not d_phys
        or len(p_phys) != prefill_count
        or len(d_phys) != decode_count
        or bool(set(p_phys) & set(d_phys))
        or (set(p_phys) | set(d_phys)) != set(visible)
    ):
        raise ValueError("1P1D role devices do not map cleanly to the allocated NPUs")
    p_devs = list(p_phys)
    d_devs = list(d_phys)
    return p_devs, d_devs, tuple(f"npu-{n}" for n in (*p_devs, *d_devs))


def _strip_kv_ports_from_serve_args(serve_args: list[str]) -> list[str]:
    normalized: list[str] = []
    idx = 0
    while idx < len(serve_args):
        token = str(serve_args[idx])
        if token == "--kv-transfer-config" and idx + 1 < len(serve_args):
            payload = json.loads(str(serve_args[idx + 1]))
            if isinstance(payload, dict):
                payload = dict(payload)
                payload.pop("kv_port", None)
                canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True)
                normalized.extend(["--kv-transfer-config", canonical])
            else:
                normalized.extend([token, str(serve_args[idx + 1])])
            idx += 2
            continue
        if token.startswith("--kv-transfer-config="):
            payload = json.loads(token.split("=", 1)[1])
            if isinstance(payload, dict):
                payload = dict(payload)
                payload.pop("kv_port", None)
                canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True)
                normalized.extend(["--kv-transfer-config", canonical])
            else:
                normalized.append(token)
            idx += 1
            continue
        normalized.append(token)
        idx += 1
    return normalized


def _reusable_pd_kv_ports(root: Path) -> dict[str, int] | None:
    record = resident.read_owner_record(root)
    if not resident.is_resident_record(record) or record.get("state") != "idle_ready":
        return None
    raw = record.get("pd_kv_ports")
    if not isinstance(raw, dict):
        return None
    p_port = raw.get("prefill")
    d_port = raw.get("decode")
    if (
        type(p_port) is not int
        or type(d_port) is not int
        or not (1 <= p_port <= 65535 and 1 <= d_port <= 65535)
        or p_port == d_port
    ):
        return None
    return {"prefill": p_port, "decode": d_port}


def _cold_devices(settings):
    prepared = Path(settings["prepared"])
    for name in ("task.json", "policy.json"):
        path = prepared / name
        if path.is_symlink() or sha256(path) != settings["prepared_files"][name]:
            raise ValueError("Cold launcher profile differs from the frozen task")
    profile = json.loads((prepared / "policy.json").read_bytes())["profile"]
    task = json.loads((prepared / "task.json").read_bytes())
    profile_spec = task["hardware_profiles"][profile]
    if "prefill_devices" in profile_spec and "decode_devices" in profile_spec:
        _, _, leases = _resolve_pd_role_physical_devices(
            int(profile_spec["prefill_devices"]),
            int(profile_spec["decode_devices"]),
            prefill_devices=settings.get("prefill_devices"),
            decode_devices=settings.get("decode_devices"),
        )
        return leases
    return _lease_devices(profile_spec["devices"], {})


def _cold_cleanup(output, exit_code):
    # The frozen launcher opens server.log before spawning. It writes a checkout only
    # after stopping and reaping both process groups, and exits 3 for an attributed
    # operator failure only after the same cleanup. A crash cannot clear the markers.
    if not (output / "server.log").exists():
        return not (output / "candidate-identity.json").exists()
    path = output / "checkout-receipt.json"
    if exit_code == 3 and not path.exists():
        return (output / "result.json").is_file()
    if path.is_symlink() or not path.is_file():
        return False
    receipt = json.loads(path.read_bytes())
    identity = output / "candidate-identity.json"
    return (receipt.get("schema_version") == 1 and receipt.get("cleanup_confirmed") is True
            and receipt.get("launcher_exit_code") == 0
            and receipt.get("candidate_identity_sha256") == sha256(identity))


@contextmanager
def cold_launch(directory, plan, pending, *, expected=None, **fields):
    """Keep the physical lease around the ordinary launcher, including after Box returns."""
    devices = _cold_devices(plan["evaluation_settings"])
    if expected is not None and tuple(expected) != devices:
        raise ValueError("Cold fallback does not own the original Box devices")
    lease = DeviceLease(resolve_box_lease_dir())
    with lease.guard_many(devices) as guard:
        record(directory, plan, pending, lease_devices=devices, cleanup_verified=False, **fields)
        code = None
        try:
            yield
        except SystemExit as exc:
            code = exc.code
            raise
        finally:
            if _cold_cleanup(directory / "measurement", code):
                guard.confirm_cleanup()
                record(directory, plan, pending, lease_devices=devices, cleanup_verified=True,
                       **fields)


def graph_profile(command, env, identity, *, policy_digest, protocol_digest):
    """Split the *verified* launcher argv into managed options and untouched serving flags."""
    leases = _lease_devices(identity["devices"], env)
    args = list(identity["serve_args"])
    if (command[1] != "serve" or command[7:] != args
            or args.count("--no-enable-prefix-caching") != 1):
        raise ValueError("Serving arguments differ from the frozen zero-cache launcher")
    args.remove("--no-enable-prefix-caching")
    engine = {"enforce_eager": False, "enable_prefix_caching": False, "disable_log_stats": False}
    for flag, parse in (
        ("tensor-parallel-size", int), ("data-parallel-size", int),
        ("compilation-config", json.loads), ("additional-config", json.loads),
        ("speculative-config", json.loads),
    ):
        option = "--" + flag
        if args.count(option) != 1:
            raise ValueError(f"Expected exactly one frozen {option}")
        i = args.index(option)
        engine[flag.replace("-", "_")] = parse(args[i + 1])
        del args[i:i + 2]
    if "--enable-expert-parallel" in args:
        args.remove("--enable-expert-parallel")
        engine["enable_expert_parallel"] = True
    native = {
        "backend": "vllm_ascend", "model": command[2], "executable": command[0],
        "source_roots": {"vllm_ascend": "{candidate}/vllm_ascend"},
        "engine_args": engine, "serve_args": args,
        "env": {name: value for name, value in env.items() if name != "PYTHONPATH"},
    }
    return PackagedGraphAdapter(
        id="packaged-ascend-graph", device=leases[0], lease_devices=leases,
        conditions_digest=policy_digest, protocol_digest=protocol_digest,
        qualification="packaged_task", round_qualification="frozen_source_tree",
        native_serve=native, rebuild=("recapture",), release_old=True,
        reset_items=("requests",), participant="worker", warmup_requests=0,
        workload="generate", workload_input={
            "prompt": "Explain how to count the words in a sentence.",
            "sampling_params": {"temperature": 0, "max_tokens": 8},
            "witness_policy": "all_ranks",
        },
    )


def _extract_side_args(raw_args, *, role_name, expected_tp, expected_kv_port):
    args = list(raw_args)
    if role_name == "prefill":
        if args.count("--enforce-eager") != 1 or args.count("--enable-prefix-caching") != 1:
            raise ValueError("Prefill Box profile requires eager mode with prefix caching")
        args.remove("--enforce-eager")
        args.remove("--enable-prefix-caching")
        prefix_caching = True
        enforce_eager = True
        compilation_config = None
    else:
        if "--enforce-eager" in args or args.count("--no-enable-prefix-caching") != 1:
            raise ValueError("Decode Box profile requires non-eager mode without prefix caching")
        args.remove("--no-enable-prefix-caching")
        prefix_caching = False
        enforce_eager = False
        if args.count("--compilation-config") != 1:
            raise ValueError("Decode Box profile requires one frozen --compilation-config")
        ci = args.index("--compilation-config")
        compilation_config = json.loads(args[ci + 1])
        del args[ci:ci + 2]

    parsed = {}
    for flag, loader in (
        ("tensor-parallel-size", int),
        ("data-parallel-size", int),
        ("pipeline-parallel-size", int),
        ("additional-config", json.loads),
        ("speculative-config", json.loads),
        ("kv-transfer-config", json.loads),
    ):
        option = "--" + flag
        if args.count(option) != 1:
            raise ValueError(f"Expected exactly one frozen {role_name} {option}")
        idx = args.index(option)
        parsed[flag.replace("-", "_")] = loader(args[idx + 1])
        del args[idx:idx + 2]

    if parsed["tensor_parallel_size"] != expected_tp:
        raise ValueError(f"Frozen {role_name} TP size disagrees with device count")
    if parsed["data_parallel_size"] != 1 or parsed["pipeline_parallel_size"] != 1:
        raise ValueError(f"Frozen {role_name} Box requires DP=1 and PP=1")

    expert_parallel = False
    if "--enable-expert-parallel" in args:
        args.remove("--enable-expert-parallel")
        expert_parallel = True

    kv_cfg = parsed["kv_transfer_config"]
    expected_kv_role = "kv_producer" if role_name == "prefill" else "kv_consumer"
    extra = kv_cfg.get("kv_connector_extra_config") if isinstance(kv_cfg, dict) else None
    if (
        not isinstance(kv_cfg, dict)
        or kv_cfg.get("kv_connector") != "MooncakeConnectorV2"
        or kv_cfg.get("kv_role") != expected_kv_role
        or kv_cfg.get("kv_port") != expected_kv_port
        or kv_cfg.get("kv_load_failure_policy") != "fail"
        or not isinstance(extra, dict)
        or extra.get("pull_transfer_mode") != "request"
        or type(extra.get("kv_lease_duration")) is not int
        or extra["kv_lease_duration"] < 6
    ):
        raise ValueError(f"Frozen {role_name} Mooncake transfer configuration is incompatible")

    return {
        "enforce_eager": enforce_eager,
        "prefix_caching": prefix_caching,
        "compilation_config": compilation_config,
        "enable_expert_parallel": expert_parallel,
        "additional_config": parsed["additional_config"],
        "speculative_config": parsed["speculative_config"],
        "kv_lease_duration": extra["kv_lease_duration"],
        "serve_args": args,
    }


def pd_graph_profile(
    commands,
    envs,
    identity,
    *,
    policy_digest,
    protocol_digest,
    reuse_kv_ports: dict[str, int] | None = None,
):
    """Split verified 1P1D launcher commands into a managed PackagedPDGraphAdapter."""
    p_cmd, d_cmd = commands["prefill"], commands["decode"]
    if (
        p_cmd[1] != "serve"
        or d_cmd[1] != "serve"
        or p_cmd[0] != d_cmd[0]
        or p_cmd[2] != d_cmd[2]
        or p_cmd[7:] != identity["prefill_serve_args"]
        or d_cmd[7:] != identity["decode_serve_args"]
    ):
        raise ValueError("1P1D serving commands differ from the frozen launcher")

    p_devs, d_devs, leases = _resolve_pd_role_physical_devices(
        int(identity["prefill_devices"]),
        int(identity["decode_devices"]),
        prefill_devices=envs["prefill"].get("ASCEND_RT_VISIBLE_DEVICES", ""),
        decode_devices=envs["decode"].get("ASCEND_RT_VISIBLE_DEVICES", ""),
        require_rt_visible=True,
    )
    if len(leases) != identity["devices"]:
        raise ValueError("1P1D Prefill and Decode physical devices must be disjoint")

    prefill = _extract_side_args(
        identity["prefill_serve_args"],
        role_name="prefill",
        expected_tp=identity["prefill_devices"],
        expected_kv_port=identity["prefill_kv_port"],
    )
    decode = _extract_side_args(
        identity["decode_serve_args"],
        role_name="decode",
        expected_tp=identity["decode_devices"],
        expected_kv_port=identity["decode_kv_port"],
    )
    if (
        prefill["kv_lease_duration"] != decode["kv_lease_duration"]
        or prefill["enable_expert_parallel"] != decode["enable_expert_parallel"]
        or prefill["additional_config"] != decode["additional_config"]
        or prefill["speculative_config"] != decode["speculative_config"]
    ):
        raise ValueError("1P1D Prefill and Decode shared engine options disagree")

    if reuse_kv_ports is not None:
        p_kv_port = int(reuse_kv_ports["prefill"])
        d_kv_port = int(reuse_kv_ports["decode"])
        if not (1 <= p_kv_port <= 65535 and 1 <= d_kv_port <= 65535) or p_kv_port == d_kv_port:
            raise ValueError("Invalid reusable 1P1D resident KV ports")
    else:
        p_kv_port = int(identity["prefill_kv_port"])
        d_kv_port = int(identity["decode_kv_port"])

    p_env_raw = {
        k: v for k, v in envs["prefill"].items() if k != "PYTHONPATH" and k not in _PD_VISIBLE_ENV
    }
    d_env_raw = {
        k: v for k, v in envs["decode"].items() if k != "PYTHONPATH" and k not in _PD_VISIBLE_ENV
    }
    shared_env = {
        k: v for k, v in p_env_raw.items() if k in d_env_raw and d_env_raw[k] == v
    }
    p_side_env = {k: v for k, v in p_env_raw.items() if k not in shared_env}
    d_side_env = {k: v for k, v in d_env_raw.items() if k not in shared_env}

    engine = {
        "enforce_eager": True,
        "disable_log_stats": False,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "additional_config": prefill["additional_config"],
        "speculative_config": prefill["speculative_config"],
    }
    if prefill["enable_expert_parallel"]:
        engine["enable_expert_parallel"] = True

    pd_plan = {
        "kv_lease_duration": prefill["kv_lease_duration"],
        "idle_hbm_tolerance_mb": int(DEFAULT_HBM_TOLERANCE_MB),
        "prefill": {
            "devices": p_devs,
            "kv_port": p_kv_port,
            "prefix_caching": True,
            "enforce_eager": True,
            "env": p_side_env,
            **({"serve_args": prefill["serve_args"]} if prefill["serve_args"] else {}),
        },
        "decode": {
            "devices": d_devs,
            "kv_port": d_kv_port,
            "prefix_caching": False,
            "enforce_eager": False,
            "compilation_config": decode["compilation_config"],
            "env": d_side_env,
            **({"serve_args": decode["serve_args"]} if decode["serve_args"] else {}),
        },
    }
    native = {
        "backend": "vllm_ascend",
        "model": p_cmd[2],
        "executable": p_cmd[0],
        "source_roots": {"vllm_ascend": "{candidate}/vllm_ascend"},
        "engine_args": engine,
        "serve_args": [],
        "env": shared_env,
        "pd": pd_plan,
    }
    return PackagedPDGraphAdapter(
        id="packaged-ascend-pd-graph",
        device=leases[0],
        lease_devices=leases,
        conditions_digest=policy_digest,
        protocol_digest=protocol_digest,
        qualification="packaged_task",
        round_qualification="frozen_source_tree",
        native_serve=native,
        rebuild=("recapture",),
        release_old=True,
        reset_items=DisaggregatedPDLab.reset_items,
        participant="pd",
        warmup_requests=0,
        workload="generate",
        workload_input={
            "prompt": _PD_PROBE_PROMPT,
            "sampling_params": {"temperature": 0, "max_tokens": 8},
            "witness_policy": "all_ranks",
        },
    )


def _log_offsets(directory):
    log_dir = directory / "worker-logs"
    if log_dir.is_symlink():
        raise ValueError("Invalid Box worker log directory")
    extra_services = [
        path for path in sorted(directory.glob("service-*"))
        if path.name != "service-runtime" and path.is_dir() and not path.is_symlink()
    ]
    locations = [directory / "service", *extra_services, *sorted(log_dir.glob("launch-*"))]
    paths = [path / name for path in locations for name in ("stdout.log", "stderr.log")]
    if any(path.is_symlink() or path.parent.is_symlink() for path in paths):
        raise ValueError("Invalid Box service log")
    return {path: path.stat().st_size if path.is_file() else 0 for path in paths}


def _retain_failure_logs(directory, service, offsets):
    target = directory / "measurement/server.log"
    if not offsets or not target.parent.is_dir():
        return False
    with target.open("xb") as log:
        # During a failed warm start the launch's log directory may have just appeared.
        for path in _log_offsets(service):
            offset = offsets.get(path, 0)
            if path.is_symlink() or path.parent.is_symlink():
                raise ValueError("Invalid Box service log")
            if not path.is_file():
                continue
            with path.open("rb") as source:
                if source.seek(0, os.SEEK_END) < offset:
                    raise ValueError("Box log was truncated during measurement")
                source.seek(offset)
                if log.tell():
                    log.write(b"\n")
                shutil.copyfileobj(source, log)
        return log.tell() > 0


class NativeRound:
    def __init__(self, root, directory, plan, pending, *, trial_stack=None, capture=None):
        self.trial_stack = trial_stack
        self.capture = capture
        self.profiling = capture is not None
        self.root, self.directory, self.plan, self.pending = root, directory, plan, pending
        self.policy = plan["round_execution"]
        self.deadline = pending["evaluation_deadline"]
        self.end = time.monotonic() + max(0, self.deadline - time.time())
        self.lease = DeviceLease(resolve_box_lease_dir())
        self.settings = {"sampling": {"stage_timeout_seconds": plan["evaluation_timeout_seconds"]}}
        zygote = self.policy.get("box_zygote", "auto")
        if zygote != "auto":
            self.settings["box_zygote"] = {"enabled": zygote == "on"}
        self.base = root / "search/benchmark-parent"
        self.attempts = []

    def _write(self, mode, *, verified=False, **fields):
        return record(
            self.directory, self.plan, self.pending, mode=mode, cleanup_verified=verified,
            routes=self.attempts, **fields,
        )

    def _acquire(self, profile, loaded):
        if time.monotonic() >= self.end:
            raise TimeoutError("Box activation exceeded the evaluation deadline")
        lock = (self.pending["path"] + "/.runtime-worker.lock"
                if self.pending["async_round"] else None)
        # Only the worker that owns the sealed attempt can mutate the resident.
        return resident.verify_and_acquire_resident(
            self.root, {**self.plan, "evaluation_settings": self.settings}, loaded,
            profile, self.lease, formal=True, caller_lock_path=lock,
            idle_timeout_seconds=resident.DEFAULT_IDLE_TIMEOUT_SECONDS,
        )

    @contextmanager
    def open(self, *, command, env, identity, parent, engine, tree, commit, requests,
             service_failure=None):
        """Expose only the inference proxy. No fallback is possible after the first request."""
        profile = graph_profile(
            command, env, identity, policy_digest=digest([self.policy, identity["serve_args"]]),
            protocol_digest=digest([self.plan["frozen_files"], self.plan["evaluation_settings"]]),
        )
        base = {"revision": commit, "reference_epoch": 0, "source_repo": str(self.base)}
        candidate = {"revision": tree, "reference_epoch": 0, "source_repo": str(engine)}
        parent(self.base)
        self._write("admitting")
        try:
            delta, reason = _classify_candidate_delta(
                base, candidate, profile, self.deadline,
                before_launch=resident.read_owner_record(self.root) is None,
            )
        except BoxError as exc:
            if exc.code not in {"restart_required", "unsupported", "invalid_request"}:
                raise
            delta, reason = None, exc.code
        changed = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(engine), "diff", "--no-renames",
             "--no-ext-diff", "--name-only", "-z", commit, tree, "--"], timeout=30,
        ).split(b"\0")
        changed = [os.fsdecode(name) for name in changed if name]
        if self.profiling and not changed:
            # A baseline diagnostic has no patch to install. Keep the verified
            # parent resident so the first candidate can use the same workers.
            with self._activate(
                profile, base, candidate, None, changed, requests, reference=True,
            ) as live:
                if live is None:
                    raise BoxSearchError("Reference profile admission failed")
                yield live
            return
        if delta is not None:
            with self._activate(profile, base, candidate, delta, changed, requests) as live:
                if live is not None:
                    yield live
                    return
            reason = self.attempts[-1]["reason"]
        if not resident.retire_resident_box(self.root, timeout=90.0):
            raise BoxSearchError("Resident retirement was not verified")
        # One-shot launch: compare the full cumulative diff against the preloaded files,
        # even if the reason for falling back was a rejected dynamic module or witness.
        with self._activate(
            profile, base, candidate, None, changed, requests, reason,
            service_failure=service_failure,
        ) as live:
            if live is not None:
                yield live
                return
        if not retire(self.root, self.policy):
            raise BoxSearchError("Unable to verify both resident and Zygote retirement")
        if self.policy["box"] == "on" or self.policy.get("box_zygote") == "on":
            raise BoxSearchError("Required native Box could not launch this service")
        if self.profiling or self.trial_stack is None:
            raise BoxSearchError("Cold fallback requires a managed trial lifetime")
        # _measure_box returns *before* the ordinary launcher runs. Its context
        # cannot own the cold lease. Transfer it to the outer benchmark child.
        self.trial_stack.enter_context(cold_launch(
            self.directory, self.plan, self.pending, expected=profile.lease_devices,
            mode="cold", reason=self.attempts[-1]["reason"], routes=self.attempts,
        ))
        yield None

    @contextmanager
    def _activate(self, profile, base, candidate, delta, changed, requests, reason=None,
                  *, service_failure=None, reference=False):
        one_shot = delta is None and not reference
        loaded = candidate if one_shot else base
        workspace = Path(loaded["source_repo"])
        proxy, owner = self._acquire(profile, loaded)
        evidence = {}
        route = {
            "requested": "reference" if reference else ("restart" if one_shot else "hot_patch"),
            "reason": reason,
            "service_id": proxy.service_id, "resident_reused": proxy.reused,
            "started_at": time.time(), "evidence": evidence,
        }
        self.attempts.append(route)
        self._write("activating")
        keep = False
        retry = False
        failure = None
        logs = {}
        try:
            pending = {
                "path": self.pending["path"], "attempt_id": self.pending["attempt_id"],
                **candidate, "parent": base, "role": "reference" if reference else "candidate",
                "box_delta": delta.payload() if delta else None,
            }
            expected = {"attempt_id": pending["attempt_id"], "revision": candidate["revision"]}
            environment = {
                **os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                "VLLM_CACHE_ROOT": str(proxy.directory / "vllm-cache"),
            }
            launch = {
                "workspace": str(workspace), "paths": {"candidate": str(workspace)},
                "environment": environment, "prefix": [], "stop_meta": None,
                "expected": {**expected, "revision": loaded["revision"]},
                "cold": one_shot, "changed_files": changed if one_shot else [],
            }
            if one_shot:
                logs = _log_offsets(proxy.directory)
            try:
                process, service = proxy.open(
                    Path(candidate["source_repo"]), [], environment, expected, pending, self.end,
                    None, evidence, on_launch_rejected=lambda: None, launch=launch,
                    attempt=(self.root, pending["path"]),
                )
            except BoxSearchError as exc:
                route.update(reason=evidence.get("fallback_reason") or str(exc))
                if not (evidence.get("restart_required") or evidence.get("startup_unsupported")):
                    if one_shot and service_failure is not None:
                        failure = service_failure("Box candidate failed to start")
                    raise
                # Only a settled admission rejection can retry, never a partial measurement.
                retry = True
            if not retry:
                endpoint = json.loads(proxy.service_receipt.read_bytes())
                if (endpoint["owner_pid"] != process.pid or process.poll() is not None
                        or endpoint["loaded_revision"] != loaded["revision"]
                        or Path(endpoint["loaded_root"]).resolve() != workspace.resolve()):
                    raise BoxSearchError("Serving endpoint is not bound to the loaded source")
                route["zygote"] = endpoint.get("zygote", {})
                zroute = service.get("zygote_route") or route["zygote"].get("last_route", {})
                mode = "reference" if reference else "hot_patch"
                if one_shot:
                    mode = "warm_restart" if zroute.get("mode") == "zygote" else "cold_restart"
                route.update(mode=mode, ready_at=time.time(), pid=process.pid,
                             workers=endpoint["boot_workers"], launch_route=zroute)
                self._write("measuring")
                stage = "profile-active" if self.profiling else "measure-benchmark"
                scope = proxy.begin_stage(stage, self.end, requests=requests)
                if scope is None:
                    raise BoxSearchError("Missing benchmark request audit")
                started = service.get("started_at") or route["started_at"]
                if isinstance(started, str):
                    started = datetime.fromisoformat(started.replace("Z", "+00:00")).timestamp()
                live = {
                    "process": process, "endpoint": endpoint["endpoint"],
                    "started_utc": datetime.fromtimestamp(
                        started, timezone.utc,
                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    **(
                        {
                            "pd_side_urls": endpoint["pd_side_urls"],
                            "pd_pids": endpoint["pd_pids"],
                            **(
                                {"pd_proxy": endpoint["pd_proxy"]}
                                if "pd_proxy" in endpoint
                                else {}
                            ),
                            **(
                                {"pd_kv_ports": endpoint["pd_kv_ports"]}
                                if "pd_kv_ports" in endpoint
                                else {}
                            ),
                        }
                        if "pd_side_urls" in endpoint
                        else {}
                    ),
                }
                logs = _log_offsets(proxy.directory)
                definition = {"id": stage}
                try:
                    if self.profiling:
                        live["profile_capture"] = self.capture(proxy, scope[0], self.end)
                    yield live
                except BaseException as exc:
                    failure = exc
                    try:
                        proxy.finish_stage(scope, {"status": "failed"}, self.end, definition)
                    except (BoxSearchError, OSError, TimeoutError) as closing:
                        # The service itself may have died. Retirement still has to succeed.
                        route["stage_error"] = type(closing).__name__
                    raise
                else:
                    proxy.finish_stage(scope, {"status": "completed"}, self.end, definition)
                finally:
                    route["audit"] = definition.get("box_request_audit")
                    route["measured_at"] = time.time()
                if not one_shot:
                    proxy.settle_round(evidence, keep=False)
                    keep = True
        finally:
            summary = resident.finish_resident_batch(
                self.root, proxy, owner, keep_alive=keep,
            )
            route["ended_at"] = time.time()
            route["disposition"] = summary["state"]
            route["cleanup_verified"] = summary.get("cleanup_verified") is True
            transactions = AttemptTransactions(
                self.root, self.pending["path"], self.pending["attempt_id"],
            )
            references, unresolved = transactions.snapshot()
            route["transactions"] = references
            self._write("settling")
            if (unresolved or not route["cleanup_verified"]
                    or summary["state"] != ("idle_ready" if keep else "absent")):
                raise BoxSearchError("Box handoff or retirement is unconfirmed")
            if failure is not None:
                self._write("failed", verified=True, tree=candidate["revision"],
                            commit=base["revision"])
                if (_retain_failure_logs(self.directory, proxy.directory, logs)
                        and "pid" not in route):
                    raise failure
        if retry:
            yield None
        else:
            live["receipt"] = self._write(
                mode, verified=True, tree=candidate["revision"], commit=base["revision"],
                requests=requests, pid=process.pid,
            )


class NativePDRound(NativeRound):
    def __init__(self, root, directory, plan, pending, *, trial_stack=None, capture=None):
        super().__init__(root, directory, plan, pending, trial_stack=trial_stack, capture=capture)
        self.settings["box_zygote"] = {"enabled": False}

    def retire_for_cold(
        self,
        *,
        reason,
        expected=None,
        prefill_devices: str | None = None,
        decode_devices: str | None = None,
    ):
        settings = self.plan["evaluation_settings"]
        if prefill_devices is not None or decode_devices is not None:
            if (
                prefill_devices != settings.get("prefill_devices")
                or decode_devices != settings.get("decode_devices")
            ):
                raise ValueError("Cold fallback role devices differ from the frozen session")
        cold_devices = _cold_devices(settings)
        if expected is not None and tuple(expected) != cold_devices:
            raise ValueError("Cold fallback does not own the original Box devices")
        if not resident.retire_resident_box(self.root, timeout=90.0):
            raise BoxSearchError("Resident retirement was not verified")
        if self.policy["box"] == "on":
            raise BoxSearchError(f"Required native Box does not support {reason}")
        if self.trial_stack is None:
            raise BoxSearchError("Cold fallback requires a managed trial lifetime")
        self.trial_stack.enter_context(cold_launch(
            self.directory, self.plan, self.pending, expected=cold_devices,
            mode="cold", reason=reason, routes=self.attempts,
        ))

    @contextmanager
    def open(self, *, commands, envs, identity, parent, engine, tree, commit, requests,
             service_failure=None):
        profile = pd_graph_profile(
            commands,
            envs,
            identity,
            policy_digest=digest([
                self.policy,
                _strip_kv_ports_from_serve_args(identity["prefill_serve_args"]),
                _strip_kv_ports_from_serve_args(identity["decode_serve_args"]),
            ]),
            protocol_digest=digest([self.plan["frozen_files"], self.plan["evaluation_settings"]]),
            reuse_kv_ports=_reusable_pd_kv_ports(self.root),
        )
        base = {"revision": commit, "reference_epoch": 0, "source_repo": str(self.base)}
        candidate = {"revision": tree, "reference_epoch": 0, "source_repo": str(engine)}
        parent(self.base)
        self._write("admitting")
        try:
            delta, reason = _classify_candidate_delta(
                base, candidate, profile, self.deadline,
                before_launch=resident.read_owner_record(self.root) is None,
            )
        except BoxError as exc:
            if exc.code not in {"restart_required", "unsupported", "invalid_request"}:
                raise
            delta, reason = None, exc.code
        changed = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(engine), "diff", "--no-renames",
             "--no-ext-diff", "--name-only", "-z", commit, tree, "--"], timeout=30,
        ).split(b"\0")
        changed = [os.fsdecode(name) for name in changed if name]
        if self.profiling and not changed:
            with self._activate(
                profile, base, candidate, None, changed, requests, reference=True,
            ) as live:
                if live is None:
                    raise BoxSearchError("Reference PD profile admission failed")
                yield live
            return
        if delta is not None:
            with self._activate(profile, base, candidate, delta, changed, requests) as live:
                if live is not None:
                    yield live
                    return
            reason = self.attempts[-1]["reason"]
        if not resident.retire_resident_box(self.root, timeout=90.0):
            raise BoxSearchError("Resident retirement was not verified")
        if self.policy["box"] == "on":
            with self._activate(
                profile, base, candidate, None, changed, requests, reason,
                service_failure=service_failure,
            ) as live:
                if live is not None:
                    yield live
                    return
            if not retire(self.root, self.policy):
                raise BoxSearchError("Unable to verify resident retirement")
            raise BoxSearchError("Required native Box could not launch this service")
        if self.trial_stack is None:
            raise BoxSearchError("Cold fallback requires a managed trial lifetime")
        self.trial_stack.enter_context(cold_launch(
            self.directory, self.plan, self.pending, expected=profile.lease_devices,
            mode="cold", reason=reason, routes=self.attempts,
        ))
        yield None


class _BaselinePidHandle:
    def __init__(self, pid: int) -> None:
        self.pid = int(pid)

    def poll(self):
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return 1
        except PermissionError:
            return None
        return None


def _rewrite_kv_port_arg(serve_args: list[str], kv_port: int) -> list[str]:
    updated: list[str] = []
    idx = 0
    while idx < len(serve_args):
        token = str(serve_args[idx])
        if token == "--kv-transfer-config" and idx + 1 < len(serve_args):
            payload = json.loads(str(serve_args[idx + 1]))
            if isinstance(payload, dict):
                payload = dict(payload, kv_port=int(kv_port))
                canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True)
                updated.extend(["--kv-transfer-config", canonical])
            else:
                updated.extend([token, str(serve_args[idx + 1])])
            idx += 2
            continue
        updated.append(token)
        idx += 1
    return updated


def measure_pd_box_baseline(
    *,
    prepared: Path,
    repo: Path,
    model_path: Path,
    output_trial: Path,
    output_identity: Path,
    prefill_devices: str | None = None,
    decode_devices: str | None = None,
    tokenizer_path: Path | None = None,
    max_model_len: int | None = None,
    ready_timeout_seconds: float = 1800.0,
    collect_timeout_seconds: float = 600.0,
) -> dict:
    """Collect and verify one clean same-proxy (box_pd_proxy) 1P1D baseline under DeviceLease."""
    from .pd_search import ManagedPDSearch

    prepared = Path(prepared).resolve(strict=True)
    repo = Path(repo).resolve(strict=True)
    model_path = Path(model_path).resolve(strict=True)
    output_trial = Path(output_trial).resolve()
    output_identity = Path(output_identity).resolve()
    if output_trial.exists() or output_identity.exists():
        raise ValueError("Box baseline output trial and identity paths must not already exist")

    benchmark = runpy.run_path(str(prepared / "benchmark.py"))
    launcher = runpy.run_path(str(prepared / "baseline.py"))
    policy, workload, _ = benchmark["load_prepared"](prepared)
    if policy["profile"] != "a2-box":
        raise ValueError("measure_pd_box_baseline requires the a2-box profile")
    commit = policy["baseline_vllm_ascend_commit"]

    host = "127.0.0.1"
    with tempfile.TemporaryDirectory(prefix="inferrsi-pd-box-baseline-") as scratch:
        scratch_root = Path(scratch)
        engine = scratch_root / "vllm-ascend"
        tree, _ = benchmark["_checkout_and_patch"](repo, commit, b"", engine)
        benchmark["_stage_gitignored_build_artifacts"](repo, engine)
        ports = benchmark["_pick_distinct_ports"](
            host,
            {
                "proxy_port": 0,
                "prefill_port": 0,
                "decode_port": 0,
                "prefill_kv_port": 0,
                "decode_kv_port": 0,
            },
        )
        commands, envs, identity = launcher["build_launch_spec"](
            task_root=prepared,
            model_path=str(model_path),
            host=host,
            proxy_port=ports["proxy_port"],
            prefill_port=ports["prefill_port"],
            decode_port=ports["decode_port"],
            prefill_kv_port=ports["prefill_kv_port"],
            decode_kv_port=ports["decode_kv_port"],
            profile_name=policy["profile"],
            vllm_ascend_dir=engine,
            verify_mode="full",
            allow_remote_model=False,
            prefill_extra_serve_args=[],
            decode_extra_serve_args=[],
            base_env=dict(os.environ),
            image_digest=policy["image_digest"],
            proxy_workers=2,
            local_ip="127.0.0.1",
            prefill_devices=prefill_devices,
            decode_devices=decode_devices,
            max_model_len=max_model_len,
        )
        profile = pd_graph_profile(
            commands,
            envs,
            identity,
            policy_digest=digest([
                "box-baseline",
                _strip_kv_ports_from_serve_args(identity["prefill_serve_args"]),
                _strip_kv_ports_from_serve_args(identity["decode_serve_args"]),
            ]),
            protocol_digest=digest(
                [policy["policy_sha256"] if "policy_sha256" in policy else policy]
            ),
        )
        requests = (
            int(policy["warmup_requests"])
            + len(workload)
            + sum(int(policy["requests_per_concurrency"] or c) for c in policy["concurrencies"])
        )
        work_root = scratch_root / "session"
        attempt_rel = "baseline-attempt"
        (work_root / attempt_rel).mkdir(parents=True)
        service_dir = work_root / "service-box-baseline"
        service_dir.mkdir(parents=True)
        lease = DeviceLease(resolve_box_lease_dir())
        with lease.guard_many(profile.lease_devices) as guard:
            settings = {
                "sampling": {"stage_timeout_seconds": float(ready_timeout_seconds)},
                "box_zygote": {"enabled": False},
            }
            service = ManagedPDSearch(
                service_dir,
                profile,
                settings,
                None,
                session_root=work_root,
                lease_dir=lease.directory,
            )
            service.service_id = uuid4().hex
            service.formal = True
            evidence: dict = {}
            attempt_id = uuid4().hex
            base = {"revision": commit, "reference_epoch": 0, "source_repo": str(engine)}
            pending = {
                "path": attempt_rel,
                "attempt_id": attempt_id,
                "revision": tree,
                "reference_epoch": 0,
                "source_repo": str(engine),
                "parent": base,
                "role": "reference",
                "box_delta": None,
            }
            expected = {"attempt_id": attempt_id, "revision": commit}
            environment = {
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "VLLM_CACHE_ROOT": str(service_dir / "vllm-cache"),
            }
            launch = {
                "workspace": str(engine),
                "paths": {"candidate": str(engine)},
                "environment": environment,
                "prefix": [],
                "stop_meta": None,
                "expected": expected,
                "cold": False,
                "changed_files": [],
            }
            deadline = (
                time.monotonic() + float(ready_timeout_seconds) + float(collect_timeout_seconds)
            )
            cleanup_ok = False
            try:
                process, owner = service.open(
                    engine,
                    [],
                    environment,
                    expected,
                    pending,
                    deadline,
                    lambda: True,
                    evidence,
                    on_launch_rejected=lambda: None,
                    launch=launch,
                    attempt=(work_root, attempt_rel),
                )
                endpoint = json.loads(service.service_receipt.read_bytes())
                proxy_url = endpoint["endpoint"]
                side_urls = endpoint.get("pd_side_urls") or {}
                pd_pids = endpoint.get("pd_pids") or {}
                pd_proxy = endpoint.get("pd_proxy") or {}
                pd_kv_ports = endpoint.get("pd_kv_ports") or {}
                prefill_url = side_urls.get("prefill")
                decode_url = side_urls.get("decode")
                if not prefill_url or not decode_url or pd_proxy.get("mode") != "box_pd_proxy":
                    raise BoxSearchError("1P1D Box baseline missing observer or proxy metadata")
                parsed_proxy = urllib.parse.urlsplit(proxy_url)
                parsed_prefill = urllib.parse.urlsplit(prefill_url)
                parsed_decode = urllib.parse.urlsplit(decode_url)
                scope = service.begin_stage("measure-baseline", deadline, requests=requests)
                if scope is None:
                    raise BoxSearchError("Missing benchmark request audit for Box baseline")
                model = identity["served_model_name"]
                prefill_ready = launcher["probe_models_endpoint"](
                    prefill_url + "/v1/models", model, timeout=10.0
                )
                decode_ready = launcher["probe_models_endpoint"](
                    decode_url + "/v1/models", model, timeout=10.0
                )
                proxy_models = launcher["probe_models_endpoint"](
                    proxy_url + "/v1/models", model, timeout=10.0
                )
                proxy_health = launcher["probe_proxy_healthcheck"](
                    proxy_url + "/healthcheck", timeout=10.0
                )
                procs = {
                    role: _BaselinePidHandle(pd_pids[role])
                    for role in ("prefill", "decode", "proxy")
                }
                if (
                    prefill_ready is None
                    or decode_ready is None
                    or proxy_models is None
                    or proxy_health is None
                    or any(proc.poll() is not None for proc in procs.values())
                ):
                    raise BoxSearchError("1P1D Box baseline readiness probes failed")
                started = owner.get("started_at") or time.time()
                if isinstance(started, str):
                    started = datetime.fromisoformat(started.replace("Z", "+00:00")).timestamp()
                started_utc = datetime.fromtimestamp(started, timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                if "prefill" in pd_kv_ports and "decode" in pd_kv_ports:
                    identity["prefill_kv_port"] = int(pd_kv_ports["prefill"])
                    identity["decode_kv_port"] = int(pd_kv_ports["decode"])
                    identity["prefill_serve_args"] = _rewrite_kv_port_arg(
                        identity["prefill_serve_args"], int(pd_kv_ports["prefill"])
                    )
                    identity["decode_serve_args"] = _rewrite_kv_port_arg(
                        identity["decode_serve_args"], int(pd_kv_ports["decode"])
                    )
                session_id = secrets.token_hex(16)
                server, thread, attestation = launcher["_start_session_attestation_server"](
                    bind_host=host,
                    probe_host=host,
                    proxy_port=parsed_proxy.port,
                    prefill_port=parsed_prefill.port,
                    decode_port=parsed_decode.port,
                    launch_session_id=session_id,
                    procs=procs,
                )
                staged_identity = scratch_root / "staged-identity.json"
                staged_trial = scratch_root / "staged-trial"
                definition = {"id": "measure-baseline"}
                try:
                    identity.update(
                        launch_mode="live",
                        proxy_port=parsed_proxy.port,
                        prefill_port=parsed_prefill.port,
                        decode_port=parsed_decode.port,
                        launch_session_id=session_id,
                        launch_pids={
                            role: procs[role].pid for role in ("prefill", "decode", "proxy")
                        },
                        session_attestation_url=attestation,
                        launch_started_utc=started_utc,
                        ready_at_utc=launcher["_utc_now"](),
                        readiness={
                            "prefill": prefill_ready,
                            "decode": decode_ready,
                            "proxy": {**proxy_models, "healthcheck": proxy_health},
                        },
                        service_lifetime="box",
                        proxy_mode="box_pd_proxy",
                        proxy_implementation=pd_proxy["implementation"],
                        box_proxy_sha256=pd_proxy["sha256"],
                        proxy_concurrency_model=pd_proxy["concurrency_model"],
                        proxy_workers=None,
                    )
                    launcher["_write_json_atomic_new"](staged_identity, identity)
                    collected = benchmark["collect"](
                        prepared,
                        staged_trial,
                        endpoint=proxy_url + "/v1/chat/completions",
                        model=model,
                        timeout=collect_timeout_seconds,
                        service_identity=staged_identity,
                        tokenizer_path=tokenizer_path or model_path,
                    )
                    if collected.get("status") != "collected":
                        raise BoxSearchError(
                            f"1P1D Box baseline collection failed: {collected.get('status')}"
                        )
                except BaseException:
                    try:
                        service.finish_stage(scope, {"status": "failed"}, deadline, definition)
                    except Exception:
                        pass
                    raise
                else:
                    service.finish_stage(scope, {"status": "completed"}, deadline, definition)
                    audit = definition.get("box_request_audit") or {}
                    if (
                        audit.get("verified") is not True
                        or audit.get("requests_required") != requests
                        or audit.get("completed_requests_delta") != requests
                        or audit.get("metrics_delta") not in (None, requests)
                    ):
                        raise BoxSearchError(
                            "1P1D Box baseline request audit did not match collected requests"
                        )
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=5.0)
            finally:
                closed = bool(service.close())
                cleanup_ok = (
                    closed is True and getattr(service, "cleanup_verified", False) is True
                )
                if cleanup_ok:
                    guard.confirm_cleanup()
            if not cleanup_ok:
                raise BoxSearchError(
                    getattr(service, "cleanup_error", None)
                    or "1P1D Box baseline cleanup was not verified"
                )
        verified = benchmark["verify_baseline"](prepared, staged_trial, staged_identity)
        output_trial.parent.mkdir(parents=True, exist_ok=True)
        output_identity.parent.mkdir(parents=True, exist_ok=True)
        lock_paths = sorted(
            {
                output_trial.parent / f".{output_trial.name}.publish.lock",
                output_identity.parent / f".{output_identity.name}.publish.lock",
            },
            key=lambda p: str(p),
        )
        with ExitStack() as publish_locks:
            for lock_path in lock_paths:
                try:
                    publish_locks.enter_context(file_lock(lock_path))
                except BlockingIOError as exc:
                    raise FileExistsError(
                        f"Concurrent publish holds lock for Box baseline output: {lock_path}"
                    ) from exc
            if (
                output_trial.exists()
                or output_trial.is_symlink()
                or output_identity.exists()
                or output_identity.is_symlink()
            ):
                raise FileExistsError("Box baseline output trial and identity paths already exist")
            tmp_trial = output_trial.parent / f".{output_trial.name}.{uuid4().hex}.tmp"
            tmp_ident = output_identity.parent / f".{output_identity.name}.{uuid4().hex}.tmp"
            published_trial_ino: int | None = None
            published_ident_ino: int | None = None
            try:
                shutil.copytree(staged_trial, tmp_trial)
                shutil.copyfile(staged_identity, tmp_ident)
                try:
                    os.rename(tmp_trial, output_trial)
                except OSError as exc:
                    if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                        raise FileExistsError(
                            f"Refusing to overwrite existing path: {output_trial}"
                        ) from exc
                    raise
                published_trial_ino = output_trial.lstat().st_ino
                try:
                    os.link(tmp_ident, output_identity)
                except OSError as exc:
                    if exc.errno == errno.EEXIST:
                        raise FileExistsError(
                            f"Refusing to overwrite existing path: {output_identity}"
                        ) from exc
                    with output_identity.open("xb") as dst:
                        dst.write(tmp_ident.read_bytes())
                published_ident_ino = output_identity.lstat().st_ino
                tmp_ident.unlink(missing_ok=True)
            except BaseException:
                shutil.rmtree(tmp_trial, ignore_errors=True)
                tmp_ident.unlink(missing_ok=True)
                if published_ident_ino is not None:
                    try:
                        if output_identity.lstat().st_ino == published_ident_ino:
                            output_identity.unlink(missing_ok=True)
                    except OSError:
                        pass
                if published_trial_ino is not None:
                    try:
                        if output_trial.lstat().st_ino == published_trial_ino:
                            shutil.rmtree(output_trial, ignore_errors=True)
                    except OSError:
                        pass
                raise
    return verified


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Packaged Ascend Box utilities")
    sub = parser.add_subparsers(dest="action", required=True)
    cmd = sub.add_parser(
        "measure-pd-box-baseline",
        help="Collect and verify a clean same-proxy (box_pd_proxy) 1P1D baseline under DeviceLease",
    )
    cmd.add_argument("--prepared", type=Path, required=True)
    cmd.add_argument("--repo", type=Path, required=True)
    cmd.add_argument("--model-path", type=Path, required=True)
    cmd.add_argument("--output-trial", type=Path, required=True)
    cmd.add_argument("--output-identity", type=Path, required=True)
    cmd.add_argument("--prefill-devices", default=None)
    cmd.add_argument("--decode-devices", default=None)
    cmd.add_argument("--tokenizer-path", type=Path, default=None)
    cmd.add_argument("--max-model-len", type=int, default=None)
    cmd.add_argument("--ready-timeout-seconds", type=float, default=1800.0)
    cmd.add_argument("--collect-timeout-seconds", type=float, default=600.0)
    args = parser.parse_args(argv)
    verified = measure_pd_box_baseline(
        prepared=args.prepared,
        repo=args.repo,
        model_path=args.model_path,
        output_trial=args.output_trial,
        output_identity=args.output_identity,
        prefill_devices=args.prefill_devices,
        decode_devices=args.decode_devices,
        tokenizer_path=args.tokenizer_path,
        max_model_len=args.max_model_len,
        ready_timeout_seconds=args.ready_timeout_seconds,
        collect_timeout_seconds=args.collect_timeout_seconds,
    )
    print(json.dumps(verified, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
