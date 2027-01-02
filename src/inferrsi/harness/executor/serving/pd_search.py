"""Admission, leases and process ownership for an xPyD Mooncake serving group."""

from __future__ import annotations

import inspect
import os
import socket
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import TimeoutExpired
from time import monotonic, sleep

from inferrsi.box.protocol import BoxError, encode
from inferrsi.box.repos.vllm_ascend.pd import PDConfig, PDHttpSide
from inferrsi.box.repos.vllm_ascend.zygote_campaign import (
    discover_ascend_container_devices,
    parse_visible_device_env,
    probe_ascend_hbm_mb,
)
from inferrsi.box.repos.vllm_common import pd_proxy as _pd_proxy_module
from inferrsi.box.repos.vllm_common.config import parse_workload_payload
from inferrsi.box.repos.vllm_common.pd_lab import (
    D,
    DisaggregatedPDLab,
    P,
    _has_positive_replays,
    valid_decode_compilation_config,
)

from ...records.atomic_json import durable_write_json
from ..local_process import supervised_service
from .box_search import (
    BoxSearchError,
    ManagedBoxSearch,
    NativeVllmBoxSearch,
    PackagedPDGraphAdapter,
    RuntimeBoxRoundAdapter,
)
from .hardware import normalize_pd_plan

_VISIBLE = {"ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"}
_PREFILL_KEYS = {
    "devices",
    "kv_port",
    "env",
    "prefix_caching",
    "enforce_eager",
    "speculative_config",
    "serve_args",
}
_DECODE_KEYS = _PREFILL_KEYS | {"compilation_config"}
_PD_FORBIDDEN_SERVE_FLAGS = frozenset({
    "--config",
    "--host",
    "--port",
    "--uds",
    "--grpc",
    "--grpc-port",
    "--headless",
    "--api-server-count",
    "--middleware",
    "--distributed-executor-backend",
    "--worker-extension-cls",
    "--enable-prefix-caching",
    "--disable-prefix-caching",
    "--no-enable-prefix-caching",
    "--enforce-eager",
    "--no-enforce-eager",
    "--tensor-parallel-size",
    "-tp",
    "--pipeline-parallel-size",
    "-pp",
    "--data-parallel-size",
    "-dp",
    "--kv-transfer-config",
    "--compilation-config",
    "--speculative-config",
    "--additional-config",
    "--enable-expert-parallel",
})


def is_pd_spec(spec) -> bool:
    native = getattr(spec, "native_serve", None)
    return isinstance(native, dict) and "pd" in native


def is_valid_pd_module(module: str, module_path: str, role: str = "worker") -> bool:
    return (
        role == "worker"
        and module.startswith("vllm_ascend.")
        and module != "vllm_ascend.distributed.kv_transfer"
        and not module.startswith("vllm_ascend.distributed.kv_transfer.")
        and module_path == module.replace(".", "/") + ".py"
    )


def pd_devices_map(plan) -> dict[str, list[int]]:
    """Return ``instance_name -> devices`` preserving 1P1D ``prefill``/``decode`` keys."""
    return {name: list(row["devices"]) for name, _, row in normalize_pd_plan(plan)}


def pd_lease_devices(plan) -> tuple[str, ...]:
    """Return ordered ``npu-<id>`` lease keys for every device across all xPyD instances."""
    return tuple(f"npu-{i}" for _, _, row in normalize_pd_plan(plan) for i in row["devices"])


def _valid_speculative_config(cfg, *, eager):
    if (
        not isinstance(cfg, dict)
        or not cfg
        or any(not isinstance(key, str) or not key for key in cfg)
    ):
        return False
    method = cfg.get("method")
    if not isinstance(method, str) or not method.strip():
        return False
    tokens = cfg.get("num_speculative_tokens")
    if tokens is not None and (type(tokens) is not int or tokens <= 0):
        return False
    spec_eager = cfg.get("enforce_eager")
    if spec_eager is not None and type(spec_eager) is not bool:
        return False
    if eager and spec_eager is False:
        return False
    return True


def _valid_pd_serve_args(args) -> bool:
    if not isinstance(args, list):
        return False
    for token in args:
        if not isinstance(token, str):
            return False
        head = token.split("=", 1)[0].replace("_", "-")
        if head in _PD_FORBIDDEN_SERVE_FLAGS:
            return False
    return True


def _validate_pd_sides(
    plan, args, *, error_cls, allow_serve_args: bool = False
) -> tuple[tuple[tuple[str, str, dict], ...], bool]:
    instances = normalize_pd_plan(plan, error_cls=error_cls)
    tp_by_role: dict[str, int] = {}
    prefix_caching_by_role: dict[str, bool] = {}
    spec_by_role: dict[str, dict | None] = {}
    serve_args_by_role: dict[str, list[str]] = {}
    decode_comp_configs: list[dict | None] = []
    decode_eager_modes: set[bool] = set()
    for _, role, row in instances:
        allowed_keys = _PREFILL_KEYS if role == P else _DECODE_KEYS
        if not allow_serve_args:
            allowed_keys = allowed_keys - {"serve_args"}
        if (
            not isinstance(row, dict)
            or set(row) - allowed_keys
            or not isinstance(row.get("devices"), list)
            or not row["devices"]
            or any(type(device) is not int or device < 0 for device in row["devices"])
            or type(row.get("kv_port")) is not int
            or not 0 < row["kv_port"] < 65536
            or type(row.get("prefix_caching", True)) is not bool
            or not isinstance(row.get("env", {}), dict)
            or any(
                not isinstance(key, str)
                or not key.startswith("HCCL_")
                or not isinstance(value, str)
                for key, value in row.get("env", {}).items()
            )
            or ("serve_args" in row and not _valid_pd_serve_args(row["serve_args"]))
        ):
            raise error_cls("invalid PD device or transport declaration")
        side_args = list(row.get("serve_args", ()))
        if serve_args_by_role.setdefault(role, side_args) != side_args:
            raise error_cls("PD instances of the same role must agree on serve_args")
        tp_size = len(row["devices"])
        if tp_by_role.setdefault(role, tp_size) != tp_size:
            raise error_cls("PD instances of the same role must share one tensor_parallel_size")
        caching = row.get("prefix_caching", True)
        if prefix_caching_by_role.setdefault(role, caching) is not caching:
            raise error_cls("PD instances of the same role must agree on prefix_caching")
        side_eager = row.get("enforce_eager", True)
        if type(side_eager) is not bool or (role == P and side_eager is not True):
            raise error_cls("PD prefill must remain eager and enforce_eager must be a boolean")
        if role == D:
            decode_eager_modes.add(side_eager)
            if side_eager and "compilation_config" in row:
                raise error_cls("eager PD decode cannot declare compilation_config")
            if not side_eager and (
                not isinstance(row.get("compilation_config"), dict)
                or not valid_decode_compilation_config(row.get("compilation_config"))
            ):
                raise error_cls(
                    "non-eager PD decode requires compilation_config "
                    "with mode=NONE and FULL_DECODE_ONLY"
                )
            decode_comp_configs.append(row.get("compilation_config"))
        if "speculative_config" in args and "speculative_config" in row:
            raise error_cls(
                "speculative_config cannot be set in both engine_args and side pd plan"
            )
        if "speculative_config" in row:
            if not _valid_speculative_config(row["speculative_config"], eager=side_eager):
                raise error_cls("invalid PD speculative_config")
            effective_spec = row["speculative_config"]
        elif "speculative_config" in args:
            if not _valid_speculative_config(args["speculative_config"], eager=side_eager):
                raise error_cls("invalid PD speculative_config")
            effective_spec = args["speculative_config"]
        else:
            effective_spec = None
        if role not in spec_by_role:
            spec_by_role[role] = effective_spec
        elif spec_by_role[role] != effective_spec:
            raise error_cls("PD instances of the same role must agree on speculative_config")
    if len(decode_eager_modes) != 1:
        raise error_cls("PD decode instances must agree on enforce_eager mode")
    if any(cfg != decode_comp_configs[0] for cfg in decode_comp_configs[1:]):
        raise error_cls("PD decode instances must agree on compilation_config")
    devices = [device for _, _, row in instances for device in row["devices"]]
    ports = [row["kv_port"] for _, _, row in instances]
    if len(devices) != len(set(devices)) or len(ports) != len(set(ports)):
        raise error_cls("PD requires disjoint devices and KV ports")
    return instances, (False in decode_eager_modes)


def _validate_pd_rebuild(spec, *, decode_graph, error_cls):
    rebuild = getattr(spec, "rebuild", ())
    sizes = getattr(spec, "sizes", None)
    release_old = getattr(spec, "release_old", False)
    if type(release_old) is not bool:
        raise error_cls("invalid PD release_old setting")
    if decode_graph:
        if (
            not isinstance(rebuild, (list, tuple))
            or tuple(rebuild) != ("recapture",)
            or (
                sizes is not None
                and (
                    not isinstance(sizes, (list, tuple))
                    or not sizes
                    or any(type(size) is not int or size <= 0 for size in sizes)
                    or len(sizes) != len(set(sizes))
                )
            )
        ):
            raise error_cls("non-eager PD decode requires rebuild=['recapture']")
    elif rebuild or sizes or release_old:
        raise error_cls("eager PD profile cannot enable graph recapture options")


def validate_pd(spec):
    native = spec.native_serve
    plan = native["pd"]
    args = native["engine_args"]
    dynamic = isinstance(spec, RuntimeBoxRoundAdapter)
    packaged = isinstance(spec, PackagedPDGraphAdapter)
    source_roots_ok = (
        native.get("source_roots") == {"vllm_ascend": "{candidate}/vllm_ascend"}
        if dynamic
        else not native.get("source_roots")
    )
    modules_ok = (
        not spec.modules
        if dynamic
        else (
            bool(spec.modules)
            and not any(
                not mod.targets
                or "*" in mod.targets
                or not is_valid_pd_module(mod.module, mod.module_path, mod.role)
                for mod in spec.modules
            )
        )
    )
    serve_args_ok = (
        _valid_pd_serve_args(native["serve_args"]) if packaged else not native["serve_args"]
    )
    if (
        not isinstance(plan, dict)
        or set(plan) - {"idle_hbm_mb", "idle_hbm_tolerance_mb"} != {P, D, "kv_lease_duration"}
        or type(plan["kv_lease_duration"]) is not int
        or plan["kv_lease_duration"] < 6
        or native["backend"] != "vllm_ascend"
        or not serve_args_ok
        or any(not isinstance(key, str) or not key.isidentifier() for key in args)
        or native.get("workspace_on_pythonpath", True) is not True
        or not source_roots_ok
        or _VISIBLE.intersection(native["env"])
        or any(
            type(args.get(field, 1)) is not int or args.get(field, 1) != 1
            for field in (
                "pipeline_parallel_size",
                "data_parallel_size",
                "decode_context_parallel_size",
                "prefill_context_parallel_size",
            )
        )
        or args.get("enforce_eager", True) is not True
        or args.keys()
        & {
            "distributed_executor_backend",
            "worker_cls",
            "enable_prefix_caching",
            "kv_transfer_config",
            "worker_extension_cls",
            "tensor_parallel_size",
            "compilation_config",
            "model",
        }
        or not spec.is_compound
        or spec.create_module_roots
        or spec.companion_test_paths
        or spec.participant != "pd"
        or spec.reset_items != DisaggregatedPDLab.reset_items
        or not modules_ok
    ):
        raise ValueError("PD requires a fixed Ascend worker profile with explicit targets")
    try:
        name, opts = parse_workload_payload(
            {"workload": spec.workload, "input": spec.workload_input}, native_http=True
        )
    except BoxError as error:
        raise ValueError("invalid PD probe") from error
    if (
        name != "generate"
        or opts["multi"]
        or opts["stream"]
        or opts["observe_targets"]
        or opts["witness_policy"] != "all_ranks"
        or {**native["default_sampling_params"], **opts["sampling_params"]}.get("temperature") != 0
    ):
        raise ValueError("PD requires one deterministic all-rank generation probe")
    instances, decode_graph = _validate_pd_sides(
        plan, args, error_cls=ValueError, allow_serve_args=packaged,
    )
    _validate_pd_rebuild(spec, decode_graph=decode_graph, error_cls=ValueError)
    devices = [device for _, _, row in instances for device in row["devices"]]
    _validate_pd_hbm_policy(plan, devices)


def _validate_pd_hbm_policy(plan, devices, *, error_cls=ValueError):
    has_caps = "idle_hbm_mb" in plan
    has_tolerance = "idle_hbm_tolerance_mb" in plan
    if has_caps and has_tolerance:
        raise error_cls("PD accepts either idle_hbm_mb or idle_hbm_tolerance_mb, not both")
    if has_caps:
        limits = plan["idle_hbm_mb"]
        if (
            not isinstance(limits, dict)
            or set(limits) != {str(i) for i in devices}
            or any(type(v) is not int or v <= 0 for v in limits.values())
        ):
            raise error_cls("PD needs an idle HBM ceiling for each assigned physical device")
    if has_tolerance:
        tolerance = plan["idle_hbm_tolerance_mb"]
        if type(tolerance) is not int or tolerance < 0:
            raise error_cls("PD idle_hbm_tolerance_mb must be a non-negative integer")


def _port_free(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("", port))
        except OSError:
            return False
        return True


def _baseline(plan, devices, *, error_cls=ValueError):
    _validate_pd_hbm_policy(plan, devices, error_cls=error_cls)
    limits = plan.get("idle_hbm_mb")
    require_idle = limits is not None or "idle_hbm_tolerance_mb" in plan
    before = probe_ascend_hbm_mb(devices, require_idle=require_idle)
    if before and limits and any(before[key] > limit for key, limit in limits.items()):
        return None
    return before


def verify_resources(plan, baseline, deadline):
    devices = tuple(int(i) for i in baseline)
    _validate_pd_hbm_policy(plan, devices)
    if "idle_hbm_mb" in plan:
        limits = plan["idle_hbm_mb"]
        require_idle = True
    elif "idle_hbm_tolerance_mb" in plan:
        tolerance = plan["idle_hbm_tolerance_mb"]
        limits = {k: baseline[k] + tolerance for k in baseline}
        require_idle = True
    else:
        limits = baseline
        require_idle = False
    instances = normalize_pd_plan(plan)
    last = None
    while True:
        now = probe_ascend_hbm_mb(
            devices,
            timeout_seconds=max(0.01, deadline - monotonic()),
            require_idle=require_idle,
        )
        if now is not None:
            last = now
        result = {}
        for name, _, row in instances:
            keys = [str(i) for i in row["devices"]]
            result[name] = {
                "hbm_released": now is not None
                and all(now[k] <= limits[k] for k in keys),
                "transport_closed": _port_free(row["kv_port"]),
                "baseline_hbm_mb": {k: baseline[k] for k in keys},
                "limit_hbm_mb": {k: limits[k] for k in keys},
                "last_hbm_mb": {k: last[k] for k in keys} if last else None,
                "require_idle": require_idle,
                "idle_verified": (now is not None) if require_idle else None,
            }
        if all(r["hbm_released"] and r["transport_closed"] for r in result.values()):
            return result
        if monotonic() >= deadline:
            return result
        sleep(0.1)


def _pd_proxy_receipt() -> dict[str, str]:
    proxy_cls = _pd_proxy_module.PDProxy
    source = Path(inspect.getsourcefile(proxy_cls) or _pd_proxy_module.__file__)
    return {
        "mode": "box_pd_proxy",
        "implementation": f"{proxy_cls.__module__}.{proxy_cls.__qualname__}",
        "sha256": sha256(source.read_bytes()).hexdigest(),
        "concurrency_model": "threading_http_server_backlog_128",
    }


class ManagedPDSearch(NativeVllmBoxSearch):
    supports_uds_profile = True

    def _build_lab(self, workspace, environment, expected, on_launch_rejected, *, launch=None):
        native = self.profile.native_serve
        plan = native["pd"]
        args = native["engine_args"]
        packaged = isinstance(self.profile, PackagedPDGraphAdapter)
        if args.get("enforce_eager", True) is not True or "compilation_config" in args:
            raise BoxError("restart_required", "PD shared engine_args must remain eager")
        instances, decode_graph = _validate_pd_sides(
            plan,
            args,
            error_cls=lambda msg: BoxError("restart_required", msg),
            allow_serve_args=packaged,
        )
        _validate_pd_rebuild(
            self.profile,
            decode_graph=decode_graph,
            error_cls=lambda msg: BoxError("restart_required", msg),
        )
        mapped = discover_ascend_container_devices()
        visible, error = parse_visible_device_env(os.environ, container_devices=mapped)
        devices = tuple(device for _, _, row in instances for device in row["devices"])
        if error or not visible or set(visible) != set(devices):
            raise BoxError("restart_required", "PD devices differ from the assigned set")
        raw_visible = [
            token.strip()
            for token in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
            if token.strip()
        ]
        logical = dict(zip(visible, raw_visible)) if len(raw_visible) == len(visible) else {}
        if len(logical) != len(devices):
            raise BoxError("restart_required", "PD needs explicit runtime-visible devices")
        baseline = _baseline(plan, devices, error_cls=lambda msg: BoxError("restart_required", msg))
        if not baseline or not all(_port_free(row["kv_port"]) for _, _, row in instances):
            raise BoxError("restart_required", "PD resource baseline is unavailable")
        role_tp = {
            role: next(len(row["devices"]) for _, r, row in instances if r == role)
            for role in (P, D)
        }
        primary_prefill = next(name for name, role, _ in instances if role == P)
        dynamic = isinstance(self.profile, RuntimeBoxRoundAdapter)
        paths = dict(launch["paths"]) if launch else {}
        paths.setdefault("candidate", str(workspace))
        trace_sources = [
            *native["env"].values(),
            *native["serve_args"],
            *(v for _, _, row in instances for v in row.get("env", {}).values()),
            *(v for _, _, row in instances for v in row.get("serve_args", ())),
        ]
        if self.directory is not None and any("{trace_dir}" in value for value in trace_sources):
            from ...profiler.capture import validate_trace_directory

            trace_dir = validate_trace_directory(
                self.directory, self.DEFAULT_PROFILE_TRACE_DIR, create=True,
            )
            self._profile_trace_rel = self.DEFAULT_PROFILE_TRACE_DIR
            self._profile_trace_dir = trace_dir
            paths.setdefault("trace_dir", str(trace_dir))

        def resolve(value):
            for key, path in paths.items():
                value = value.replace("{" + key + "}", path)
            return value

        resolved_executable = resolve(native["executable"])
        if dynamic:
            source_roots = {
                key: resolve(path) for key, path in native.get("source_roots", {}).items()
            }
            if any(
                not Path(path).resolve().is_relative_to(Path(workspace).resolve())
                for path in source_roots.values()
            ):
                raise BoxError("restart_required", "qualified PD source escapes loaded checkout")
        else:
            source_roots = {"vllm_ascend": str(workspace / "vllm_ascend")}
        service_cwd = self._service_cwd(workspace) if packaged else workspace
        service_env = self._service_env(workspace, environment) if packaged else environment

        def build(name, role_name, kv_role, row):
            extra = {
                s: {"dp_size": 1, "pp_size": 1, "tp_size": role_tp[s]} for s in (P, D)
            }
            extra.update(kv_lease_duration=plan["kv_lease_duration"], pull_transfer_mode="request")
            transfer = dict(
                kv_connector="MooncakeConnectorV2",
                kv_role=kv_role,
                kv_port=row["kv_port"],
                kv_load_failure_policy="fail",
                kv_connector_extra_config=extra,
            )
            native_env = {key: resolve(value) for key, value in native["env"].items()}
            side_env = {key: resolve(value) for key, value in row.get("env", {}).items()}
            env = {
                **native_env,
                **side_env,
                "PYTHONPATH": os.pathsep.join(
                    filter(
                        None,
                        (
                            str(workspace),
                            native_env.get("PYTHONPATH"),
                            environment.get("PYTHONPATH"),
                        ),
                    )
                ),
                "ASCEND_RT_VISIBLE_DEVICES": ",".join(logical[i] for i in row["devices"]),
            }
            side_eager = True if role_name == P else row.get("enforce_eager", True)
            engine_args = {
                **deepcopy(args),
                "enforce_eager": side_eager,
                "tensor_parallel_size": len(row["devices"]),
                "enable_prefix_caching": row.get("prefix_caching", True),
                "kv_transfer_config": transfer,
            }
            if role_name == D and not side_eager:
                engine_args["compilation_config"] = deepcopy(row["compilation_config"])
            if "speculative_config" in row:
                engine_args["speculative_config"] = deepcopy(row["speculative_config"])
            side_serve_args = tuple(
                resolve(value) for value in (*native["serve_args"], *row.get("serve_args", ()))
            )
            cfg = PDConfig(
                model=native["model"],
                env=env,
                engine_args=engine_args,
                allowed_modules=(
                    None if dynamic else tuple(m.module for m in self.profile.modules)
                ),
                allowed_targets=(
                    None
                    if dynamic
                    else tuple(f"{m.module}:{t}" for m in self.profile.modules for t in m.targets)
                ),
                **(
                    {"module_prefixes": ("vllm_ascend.",), "auto_bind_modules": True}
                    if dynamic
                    else {}
                ),
                source_roots=source_roots,
                expected_versions=native.get("expected_versions"),
                default_sampling_params=native["default_sampling_params"],
            )

            @contextmanager
            def domain(argv, number):
                def launch_rejected():
                    self._launch_unconfirmed = False
                    on_launch_rejected()

                self._launch_unconfirmed = True
                directory = self.directory / (
                    "service" if name == primary_prefill else f"service-{name}"
                )
                durable_write_json(
                    self.directory / f"pd-launch-{name}.json",
                    {
                        "instance": name,
                        "service_id": self.service_id,
                        "lease_id": self.start_identity.lease_id,
                    },
                )
                with supervised_service(
                    [*(launch["prefix"] if launch else ()), *argv],
                    service_cwd,
                    service_env,
                    directory,
                    {**(expected or {}), "service_id": self.service_id},
                    on_launch_rejected=launch_rejected,
                    drain_seconds=getattr(self.profile, "drain_seconds", None),
                ) as owned:
                    try:
                        yield owned
                    finally:
                        process, _ = owned
                        if process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(timeout=4)
                            except TimeoutExpired:
                                pass

            return PDHttpSide(
                cfg,
                f"{self.start_identity.lease_id}-{name}",
                domain,
                executable=resolved_executable,
                serve_args=side_serve_args,
                wait_timeout=self._timeout,
            )

        prefill_sides = {
            name: build(name, P, "kv_producer", row)
            for name, role_name, row in instances
            if role_name == P
        }
        decode_sides = {
            name: build(name, D, "kv_consumer", row)
            for name, role_name, row in instances
            if role_name == D
        }
        return DisaggregatedPDLab(
            prefill_sides,
            decode_sides,
            self.start_identity.lease_id,
            timeout=self._timeout,
            cleanup_resources=lambda end: verify_resources(plan, baseline, end),
            observe_sides=packaged,
        )

    def _boot_workers(self):
        return [
            {"side": name, **worker}
            for name, side in self._lab.sides.items()
            for worker in side.startup["workers"]
        ]

    def _extra_service_receipt(self):
        if not isinstance(self.profile, PackagedPDGraphAdapter):
            return {}
        return {
            "pd_side_urls": self._lab.side_urls,
            "pd_pids": {
                **{name: side._process.pid for name, side in self._lab.sides.items()},
                "proxy": os.getpid(),
            },
            "pd_proxy": _pd_proxy_receipt(),
            "pd_kv_ports": {
                name: int(side.config.engine_args["kv_transfer_config"]["kv_port"])
                for name, side in self._lab.sides.items()
            },
        }

    def _activate_reference(self, pending, evidence):
        if (
            pending["box_delta"] is not None
            or self.parent_hashes
            or self.parent_stack
            or self.loaded_revision != self.parent_revision
            or self.loaded_revision != pending["parent"]["revision"]
        ):
            raise BoxSearchError("Expected an unmodified packaged PD reference")
        self._prove_parent(evidence, "source_before")
        reset = self._receipt(evidence, "evaluation_reset", self.box.reset("state"))
        workers = self._workers()
        participants = reset["participants"]
        if (
            reset["source_hashes"]
            or reset["patch_stack"]
            or len(participants) != len(workers)
            or any(
                participants.get(f"{w['side']}/workers/rank0:{w['rank']}", {}).get("pid")
                != w["pid"]
                for w in workers
            )
        ):
            raise BoxSearchError("Reference PD reset did not prove the launched worker ranks")
        self._lab.open_cold_serving(min(self.end, monotonic() + self._timeout), open_stage=False)
        digest = sha256(encode({"loaded_revision": self.loaded_revision})).hexdigest()
        self._provenance = self.provenance(self.loaded_revision, digest, self.box.identity)
        self._current_evidence = evidence
        evidence.update(activation=self._provenance, workers=workers)

    def _workers(self):
        return [
            {"side": name, **{k: w[k] for k in ("rank", "pid", "device")}}
            for name, side in self._lab.sides.items()
            for w in side.startup["workers"]
        ]

    def _verify_formal_check_workers(self, evidence):
        workers = self._workers()
        details = evidence["check"]["details"]
        participants = details.get("participants") or {}
        if (
            details.get("witness_policy") != "all_ranks"
            or not details.get("kv_handoff_witness")
            or any(
                participants.get(f"{worker['side']}/workers/rank0:{worker['rank']}", {}).get("pid")
                != worker["pid"]
                for worker in workers
            )
        ):
            raise BoxSearchError("Native PD Box check did not prove the launched worker ranks")
        evidence["workers"] = workers

    def require_owner(self):
        ManagedBoxSearch.require_owner(self)
        if not self._lab.healthy():
            self._lab.isolate()
            raise BoxSearchError("PD owner or worker lost")

    def _snapshot_parent(self, evidence):
        super()._snapshot_parent(evidence)
        if (
            self.formal
            and not isinstance(self.profile, RuntimeBoxRoundAdapter)
            and self._lab._parent_output is None
        ):
            self._check(evidence, "parent_boot_check", self._parent_witnesses)

    def open(
        self, workspace, argv, environment, expected, pending, end, close_external, evidence,
        *, on_launch_rejected, launch=None, attempt=None,
    ):
        result = super().open(
            workspace,
            argv,
            environment,
            expected,
            pending,
            end,
            close_external,
            evidence,
            on_launch_rejected=on_launch_rejected,
            launch=launch,
            attempt=attempt,
        )
        if launch and launch.get("cold"):
            evidence["pd_processes"] = {
                name: {
                    "pid": side._process.pid,
                    "process_group_id": side.startup["process_group_id"],
                    "workers": [
                        {k: w[k] for k in ("pid", "rank", "device")}
                        for w in side.startup["workers"]
                    ],
                }
                for name, side in self._lab.sides.items()
            }
            self._lab.open_cold_serving(
                min(self.end, monotonic() + self._timeout),
                open_stage=not isinstance(self.profile, PackagedPDGraphAdapter),
            )
        return result

    def settle_round(self, evidence, *, keep):
        if (
            self._current_evidence
            and self._current_evidence.get("cold_loaded")
            and self._lab is not None
            and self._lab.proxy is not None
            and self._lab.proxy.stage == "cold"
        ):
            self._lab.finish_inference_stage("cold", monotonic() + self._timeout)
        super().settle_round(evidence, keep=keep)

    def _activate(self, workspace, expected, pending, evidence, started, **kwargs):
        evidence["pd_processes"] = {
            name: {
                "pid": side._process.pid,
                "process_group_id": side.startup["process_group_id"],
                "workers": [
                    {k: w[k] for k in ("pid", "rank", "device")} for w in side.startup["workers"]
                ],
            }
            for name, side in self._lab.sides.items()
        }
        try:
            super()._activate(workspace, expected, pending, evidence, started, **kwargs)
        except BoxSearchError:
            if (
                not self.formal
                and pending["role"] == "candidate"
                and not self.box.isolated
                and evidence.get("install", {}).get("code") == "ok"
                and evidence.get("check", {}).get("code") == "workload_error"
            ):
                self.restored(evidence)
                evidence["candidate_rejected"] = True
            raise

    def _restore_parent(self, evidence, creates):
        super()._restore_parent(evidence, creates)
        # A reset advances the group, so prove the restored generation before reopening.
        evidence["parent_restored"] = False
        self._check(evidence, "reset_check", self._parent_witnesses)
        evidence["parent_restored"] = True

    def _graph_capture_proved(self, evidence, key, details):
        if key != "check":
            return frozenset()
        return self._graph_capture_proved_targets(evidence, details, require_pd_flag=True)

    def _check(self, evidence, key, groups):
        if not self._lab.active and self._lab.graph_sides:
            check = self.box.check(
                self.profile.workload, self.profile.workload_input, cancellation=self.cancellation
            )
            details = self._receipt(evidence, key, check)
            if not self.box.accept_evidence(check):
                raise BoxSearchError("Box check did not prove the current workload and target")
            participants = details.get("participants") or {}
            by_side = {
                name: [row for row in participants.values() if row.get("side") == name]
                for name in self._lab.sides
            }
            if any(not rows for rows in by_side.values()):
                raise BoxSearchError("PD probe missed an enrolled rank")
            replayed_by_side = {
                name: (
                    name in self._lab.graph_sides
                    and all(_has_positive_replays(row) for row in rows)
                )
                for name, rows in by_side.items()
            }
            for group in groups:
                matched_any = False
                for name, rows in by_side.items():
                    side_targets = [
                        t for t in group if t.partition(":")[0] in self._lab.loaded.get(name, ())
                    ]
                    if not side_targets:
                        continue
                    matched_any = True
                    if not (
                        replayed_by_side[name]
                        or all(
                            any(row.get("witnesses", {}).get(t, 0) > 0 for t in side_targets)
                            for row in rows
                        )
                    ):
                        raise BoxSearchError("PD probe missed an enrolled rank")
                if not matched_any:
                    raise BoxSearchError("PD probe missed an enrolled rank")
            return details
        details = super()._check(evidence, key, groups)
        graph_captured = self._graph_capture_proved(evidence, key, details)
        if not self._hits(
            details["witnesses"], groups, all_ranks=True, graph_captured=graph_captured,
        ):
            raise BoxSearchError("PD probe missed an enrolled rank")
        return details
