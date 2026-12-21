"""Admission, leases and process ownership for a single Mooncake PD pair."""

from __future__ import annotations

import os
import socket
from contextlib import contextmanager
from copy import deepcopy
from subprocess import TimeoutExpired
from time import monotonic, sleep

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_ascend.pd import PDConfig, PDHttpSide
from inferrsi.box.repos.vllm_ascend.zygote_campaign import (
    discover_ascend_container_devices,
    parse_visible_device_env,
    probe_ascend_hbm_mb,
)
from inferrsi.box.repos.vllm_common.config import parse_workload_payload
from inferrsi.box.repos.vllm_common.pd_lab import (
    D,
    DisaggregatedPDLab,
    P,
    _has_positive_replays,
    valid_decode_compilation_config,
)

from ..local_process import supervised_service
from .box_search import BoxSearchError, NativeVllmBoxSearch

_VISIBLE = {"ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"}
_PREFILL_KEYS = {
    "devices",
    "kv_port",
    "env",
    "prefix_caching",
    "enforce_eager",
    "speculative_config",
}
_DECODE_KEYS = _PREFILL_KEYS | {"compilation_config"}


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


def _validate_pd_sides(plan, args, *, error_cls):
    for side in (P, D):
        row = plan[side]
        allowed_keys = _PREFILL_KEYS if side == P else _DECODE_KEYS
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
        ):
            raise error_cls("invalid PD device or transport declaration")
        side_eager = row.get("enforce_eager", True)
        if type(side_eager) is not bool or (side == P and side_eager is not True):
            raise error_cls("PD prefill must remain eager and enforce_eager must be a boolean")
        if side == D:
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
        if "speculative_config" in args and "speculative_config" in row:
            raise error_cls(
                "speculative_config cannot be set in both engine_args and side pd plan"
            )
        if "speculative_config" in row:
            if not _valid_speculative_config(row["speculative_config"], eager=side_eager):
                raise error_cls("invalid PD speculative_config")
        elif "speculative_config" in args:
            if not _valid_speculative_config(args["speculative_config"], eager=side_eager):
                raise error_cls("invalid PD speculative_config")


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
    if (
        not isinstance(plan, dict)
        or set(plan) - {"idle_hbm_mb"} != {P, D, "kv_lease_duration"}
        or type(plan["kv_lease_duration"]) is not int
        or plan["kv_lease_duration"] < 6
        or native["backend"] != "vllm_ascend"
        or native["serve_args"]
        or any(not isinstance(key, str) or not key.isidentifier() for key in args)
        or native.get("workspace_on_pythonpath", True) is not True
        or native.get("source_roots")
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
        or any(
            not mod.targets
            or "*" in mod.targets
            or mod.role != "worker"
            or not mod.module.startswith("vllm_ascend.")
            or mod.module.startswith(("vllm_ascend.distributed.kv_transfer.",))
            or mod.module_path != mod.module.replace(".", "/") + ".py"
            for mod in spec.modules
        )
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
    _validate_pd_sides(plan, args, error_cls=ValueError)
    _validate_pd_rebuild(
        spec, decode_graph=plan[D].get("enforce_eager", True) is False, error_cls=ValueError
    )
    devices = plan[P]["devices"] + plan[D]["devices"]
    if len(devices) != len(set(devices)) or plan[P]["kv_port"] == plan[D]["kv_port"]:
        raise ValueError("PD requires disjoint devices and KV ports")
    if "idle_hbm_mb" in plan:
        limits = plan["idle_hbm_mb"]
        if (
            not isinstance(limits, dict)
            or set(limits) != {str(i) for i in devices}
            or any(type(v) is not int or v <= 0 for v in limits.values())
        ):
            raise ValueError("PD needs an idle HBM ceiling for each assigned physical device")


def _port_free(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("", port))
        except OSError:
            return False
        return True


def _baseline(plan, devices):
    limits = plan.get("idle_hbm_mb")
    before = probe_ascend_hbm_mb(devices, require_idle=limits is not None)
    if before and limits and any(before[key] > limit for key, limit in limits.items()):
        return None
    return before


def verify_resources(plan, baseline, deadline):
    limits = plan.get("idle_hbm_mb", baseline)
    require_idle = "idle_hbm_mb" in plan
    devices = tuple(int(i) for i in baseline)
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
        for name in (P, D):
            row = plan[name]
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


class ManagedPDSearch(NativeVllmBoxSearch):
    supports_uds_profile = False

    def _build_lab(self, workspace, environment, expected, on_launch_rejected, *, launch=None):
        native = self.profile.native_serve
        plan = native["pd"]
        args = native["engine_args"]
        if args.get("enforce_eager", True) is not True or "compilation_config" in args:
            raise BoxError("restart_required", "PD shared engine_args must remain eager")
        _validate_pd_sides(
            plan,
            args,
            error_cls=lambda msg: BoxError("restart_required", msg),
        )
        _validate_pd_rebuild(
            self.profile,
            decode_graph=plan[D].get("enforce_eager", True) is False,
            error_cls=lambda msg: BoxError("restart_required", msg),
        )
        mapped = discover_ascend_container_devices()
        visible, error = parse_visible_device_env(os.environ, container_devices=mapped)
        devices = tuple(plan[P]["devices"] + plan[D]["devices"])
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
        baseline = _baseline(plan, devices)
        if not baseline or not all(_port_free(plan[s]["kv_port"]) for s in (P, D)):
            raise BoxError("restart_required", "PD resource baseline is unavailable")

        def build(name, role):
            row = plan[name]
            extra = {
                s: {"dp_size": 1, "pp_size": 1, "tp_size": len(plan[s]["devices"])} for s in (P, D)
            }
            extra.update(kv_lease_duration=plan["kv_lease_duration"], pull_transfer_mode="request")
            transfer = dict(
                kv_connector="MooncakeConnectorV2",
                kv_role=role,
                kv_port=row["kv_port"],
                kv_load_failure_policy="fail",
                kv_connector_extra_config=extra,
            )
            env = {
                **native["env"],
                **row.get("env", {}),
                "PYTHONPATH": os.pathsep.join(
                    filter(
                        None,
                        (
                            str(workspace),
                            native["env"].get("PYTHONPATH"),
                            environment.get("PYTHONPATH"),
                        ),
                    )
                ),
                "ASCEND_RT_VISIBLE_DEVICES": ",".join(logical[i] for i in row["devices"]),
            }
            side_eager = True if name == P else row.get("enforce_eager", True)
            engine_args = {
                **deepcopy(args),
                "enforce_eager": side_eager,
                "tensor_parallel_size": len(row["devices"]),
                "enable_prefix_caching": row.get("prefix_caching", True),
                "kv_transfer_config": transfer,
            }
            if name == D and not side_eager:
                engine_args["compilation_config"] = deepcopy(row["compilation_config"])
            if "speculative_config" in row:
                engine_args["speculative_config"] = deepcopy(row["speculative_config"])
            cfg = PDConfig(
                model=native["model"],
                env=env,
                engine_args=engine_args,
                allowed_modules=tuple(m.module for m in self.profile.modules),
                allowed_targets=tuple(
                    f"{m.module}:{t}" for m in self.profile.modules for t in m.targets
                ),
                source_roots={"vllm_ascend": str(workspace / "vllm_ascend")},
                expected_versions=native.get("expected_versions"),
                default_sampling_params=native["default_sampling_params"],
            )

            @contextmanager
            def domain(argv, number):
                self._launch_unconfirmed = True
                directory = self.directory / ("service" if name == P else "service-decode")
                with supervised_service(
                    argv,
                    workspace,
                    environment,
                    directory,
                    expected,
                    on_launch_rejected=on_launch_rejected,
                    drain_seconds=self.profile.drain_seconds,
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
                executable=native["executable"],
                wait_timeout=self._timeout,
            )

        return DisaggregatedPDLab(
            build(P, "kv_producer"),
            build(D, "kv_consumer"),
            self.start_identity.lease_id,
            timeout=self._timeout,
            cleanup_resources=lambda end: verify_resources(plan, baseline, end),
        )

    def require_owner(self):
        super().require_owner()
        if not self._lab.healthy():
            self._lab.isolate()
            raise BoxSearchError("PD owner or worker lost")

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
                pending["role"] == "candidate"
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

    def _check(self, evidence, key, groups):
        if not self._lab.active and D in self._lab.graph_sides:
            check = self.box.check(
                self.profile.workload, self.profile.workload_input, cancellation=self.cancellation
            )
            details = self._receipt(evidence, key, check)
            if not self.box.accept_evidence(check):
                raise BoxSearchError("Box check did not prove the current workload and target")
            participants = details.get("participants") or {}
            p_ranks = [row for row in participants.values() if row.get("side") == P]
            d_ranks = [row for row in participants.values() if row.get("side") == D]
            if not p_ranks or not d_ranks:
                raise BoxSearchError("PD probe missed an enrolled rank")
            d_replayed = all(_has_positive_replays(row) for row in d_ranks)
            for group in groups:
                p_targets = [
                    t for t in group if t.partition(":")[0] in self._lab.loaded.get(P, ())
                ]
                d_targets = [
                    t for t in group if t.partition(":")[0] in self._lab.loaded.get(D, ())
                ]
                if not p_targets and not d_targets:
                    raise BoxSearchError("PD probe missed an enrolled rank")
                if p_targets and not all(
                    any(row.get("witnesses", {}).get(t, 0) > 0 for t in p_targets)
                    for row in p_ranks
                ):
                    raise BoxSearchError("PD probe missed an enrolled rank")
                if d_targets and not (
                    d_replayed
                    or all(
                        any(row.get("witnesses", {}).get(t, 0) > 0 for t in d_targets)
                        for row in d_ranks
                    )
                ):
                    raise BoxSearchError("PD probe missed an enrolled rank")
            return details
        details = super()._check(evidence, key, groups)
        if not self._hits(details["witnesses"], groups, all_ranks=True):
            raise BoxSearchError("PD probe missed an enrolled rank")
        return details
