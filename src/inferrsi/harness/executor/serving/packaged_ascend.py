"""A sealed benchmark source tree on the managed vLLM-Ascend Box lifecycle.

Every patch is cumulative against one immutable, independently revalidated base. After
measurement the resident is restored to that base. Selection stays with the task grader.
A candidate that cannot be installed may start once from the session Zygote, but never
becomes the next patch parent merely because it started successfully.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_ascend import (
    discover_ascend_container_devices,
    parse_visible_device_env,
)
from inferrsi.box.repos.vllm_common.pd_lab import DisaggregatedPDLab

from ...records.artifact_primitives import digest, sha256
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


def _cold_devices(settings):
    prepared = Path(settings["prepared"])
    for name in ("task.json", "policy.json"):
        path = prepared / name
        if path.is_symlink() or sha256(path) != settings["prepared_files"][name]:
            raise ValueError("Cold launcher profile differs from the frozen task")
    profile = json.loads((prepared / "policy.json").read_bytes())["profile"]
    task = json.loads((prepared / "task.json").read_bytes())
    return _lease_devices(task["hardware_profiles"][profile]["devices"], {})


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


def pd_graph_profile(commands, envs, identity, *, policy_digest, protocol_digest):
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

    mapped = discover_ascend_container_devices()
    visible, error = parse_visible_device_env(os.environ, container_devices=mapped)
    raw_visible = [
        tok.strip()
        for tok in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
        if tok.strip()
    ]
    if (
        error
        or not visible
        or len(visible) != identity["devices"]
        or len(raw_visible) != len(visible)
    ):
        raise ValueError("Cannot establish a unique physical NPU mapping for 1P1D Box")
    to_physical = dict(zip(raw_visible, visible))
    p_tokens = [
        tok.strip()
        for tok in envs["prefill"].get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
        if tok.strip()
    ]
    d_tokens = [
        tok.strip()
        for tok in envs["decode"].get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
        if tok.strip()
    ]
    if (
        len(p_tokens) != identity["prefill_devices"]
        or len(d_tokens) != identity["decode_devices"]
        or any(tok not in to_physical for tok in (*p_tokens, *d_tokens))
    ):
        raise ValueError("1P1D role devices do not map cleanly to the allocated NPUs")
    p_devs = [to_physical[tok] for tok in p_tokens]
    d_devs = [to_physical[tok] for tok in d_tokens]
    if len(set(p_devs) | set(d_devs)) != identity["devices"]:
        raise ValueError("1P1D Prefill and Decode physical devices must be disjoint")
    leases = tuple(f"npu-{n}" for n in (*p_devs, *d_devs))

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
        "prefill": {
            "devices": p_devs,
            "kv_port": int(identity["prefill_kv_port"]),
            "prefix_caching": True,
            "enforce_eager": True,
            "env": p_side_env,
            **({"serve_args": prefill["serve_args"]} if prefill["serve_args"] else {}),
        },
        "decode": {
            "devices": d_devs,
            "kv_port": int(identity["decode_kv_port"]),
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
                        {"pd_side_urls": endpoint["pd_side_urls"], "pd_pids": endpoint["pd_pids"]}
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

    def retire_for_cold(self, *, reason, expected=None):
        if not resident.retire_resident_box(self.root, timeout=90.0):
            raise BoxSearchError("Resident retirement was not verified")
        if self.policy["box"] == "on":
            raise BoxSearchError(f"Required native Box does not support {reason}")
        if self.trial_stack is None:
            raise BoxSearchError("Cold fallback requires a managed trial lifetime")
        self.trial_stack.enter_context(cold_launch(
            self.directory, self.plan, self.pending, expected=expected,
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
                identity["prefill_serve_args"],
                identity["decode_serve_args"],
            ]),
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
