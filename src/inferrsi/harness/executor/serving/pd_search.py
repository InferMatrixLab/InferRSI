"""Admission, leases and process ownership for a single eager Mooncake pair."""

from __future__ import annotations

import os
import socket
from contextlib import contextmanager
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
from inferrsi.box.repos.vllm_common.pd_lab import D, DisaggregatedPDLab, P

from ..local_process import supervised_service
from .box_search import BoxSearchError, NativeVllmBoxSearch

_VISIBLE = {"ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"}


def validate_pd(spec):
    native = spec.native_serve
    plan = native["pd"]
    args = native["engine_args"]
    if (
        not isinstance(plan, dict)
        or set(plan) != {P, D, "kv_lease_duration"}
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
            "speculative_config",
            "compilation_config",
            "model",
        }
        or not spec.is_compound
        or spec.rebuild
        or spec.sizes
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
        raise ValueError("PD requires a fixed eager Ascend worker profile with explicit targets")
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
    for side in (P, D):
        row = plan[side]
        if (
            not isinstance(row, dict)
            or set(row) - {"devices", "kv_port", "env", "prefix_caching"}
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
            raise ValueError("invalid PD device or transport declaration")
    devices = plan[P]["devices"] + plan[D]["devices"]
    if len(devices) != len(set(devices)) or plan[P]["kv_port"] == plan[D]["kv_port"]:
        raise ValueError("PD requires disjoint devices and KV ports")


def _port_free(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("", port))
        except OSError:
            return False
        return True


def verify_resources(plan, baseline, deadline):
    while True:
        now = probe_ascend_hbm_mb(
            tuple(int(i) for i in baseline), timeout_seconds=max(0.01, deadline - monotonic())
        )
        result = {}
        for name in (P, D):
            row = plan[name]
            result[name] = {
                "hbm_released": now is not None
                and all(now[str(i)] <= baseline[str(i)] for i in row["devices"]),
                "transport_closed": _port_free(row["kv_port"]),
            }
        if all(all(row.values()) for row in result.values()) or monotonic() >= deadline:
            return result
        sleep(0.1)


class ManagedPDSearch(NativeVllmBoxSearch):
    supports_uds_profile = False

    def _build_lab(self, workspace, environment, expected, on_launch_rejected, *, launch=None):
        native = self.profile.native_serve
        plan = native["pd"]
        mapped = discover_ascend_container_devices()
        visible, error = parse_visible_device_env(os.environ, container_devices=mapped)
        devices = tuple(plan[P]["devices"] + plan[D]["devices"])
        if error or not visible or set(visible) != set(devices):
            raise BoxError("restart_required", "PD devices differ from the assigned set")
        logical = dict(zip(visible, os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")))
        if len(logical) != len(devices):
            raise BoxError("restart_required", "PD needs explicit runtime-visible devices")
        baseline = probe_ascend_hbm_mb(devices)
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
            cfg = PDConfig(
                model=native["model"],
                env=env,
                engine_args={
                    **native["engine_args"],
                    "enforce_eager": True,
                    "tensor_parallel_size": len(row["devices"]),
                    "enable_prefix_caching": row.get("prefix_caching", True),
                    "kv_transfer_config": transfer,
                },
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
        details = super()._check(evidence, key, groups)
        if not self._hits(details["witnesses"], groups, all_ranks=True):
            raise BoxSearchError("PD probe missed an enrolled rank")
        return details
