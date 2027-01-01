"""Private Ascend PD role endpoint and the Mooncake pull barrier."""

from __future__ import annotations

import json
import os
import stat
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import sleep

from ...protocol import BoxError
from ..vllm_common.http_lab import NativeHttpVllmLab, _remaining
from ..vllm_common.pd_lab import valid_decode_compilation_config
from ..vllm_common.pd_proxy import require
from .config import VllmAscendConfig
from .pd_mooncake_shim import SHIM_ENV, write_bootstrap_dir
from .worker import AscendWorkerExtension


class PDConfig(VllmAscendConfig):
    @property
    def pd_role(self):
        return self.engine_args["kv_transfer_config"]["kv_role"]

    def effective_engine_args(self):
        return {
            **super().effective_engine_args(),
            "worker_extension_cls": f"{__name__}.PDWorkerExtension",
        }

    def is_module_allowed(self, module_name: str, *, create: bool = False) -> bool:
        if create or "@" in module_name:
            return False
        if (
            module_name == "vllm_ascend.distributed.kv_transfer"
            or module_name.startswith("vllm_ascend.distributed.kv_transfer.")
        ):
            return False
        return super().is_module_allowed(module_name, create=False)

    @classmethod
    def from_dict(cls, data):
        config = super().from_dict(data)
        if config.auto_bind_modules:
            return replace(config, preload_modules=(), preload_core_modules=())
        # Never import an unloaded module to manufacture a binding on the other side.
        loaded = tuple(name for name in config.allowed_modules if name in sys.modules)
        return replace(config, preload_modules=loaded, preload_core_modules=())


class PDWorkerExtension(AscendWorkerExtension):
    box_config_cls = PDConfig

    def box_verify_boot(
        self, identity, config_values, native_http=False, create_root=None
    ):
        config = self.box_config_cls.from_dict(config_values)
        effective = config.effective_engine_args()
        wants_graph = effective["enforce_eager"] is False
        kv_transfer = effective.get("kv_transfer_config")
        pd_role = kv_transfer.get("kv_role") if isinstance(kv_transfer, dict) else None
        if wants_graph and (
            pd_role != "kv_consumer"
            or not valid_decode_compilation_config(effective.get("compilation_config"))
        ):
            raise BoxError(
                "restart_required",
                "PD non-eager mode requires kv_consumer with mode=NONE and FULL_DECODE_ONLY",
            )
        reply = super().box_verify_boot(
            identity, config_values, native_http=native_http, create_root=create_root
        )
        has_graphs = self.box_service.graphs is not None
        if wants_graph != has_graphs or (has_graphs and config.pd_role != "kv_consumer"):
            for managed in self.box_service.endpoint.log.modules.values():
                managed.deactivate()
            self.box_service.endpoint._isolated = True
            del self.box_service
            raise BoxError(
                "restart_required",
                "PD worker graph recapture state differs from configured role",
            )
        return {**reply, "graphs_enabled": has_graphs}

    def box_pd_status(self, action="status", prefix=None):
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        service = self.box_service
        service.verify_runtime()
        connector = get_kv_transfer_group()
        config = service.config
        require(
            (service.graphs is not None)
            == (config.effective_engine_args()["enforce_eager"] is False),
            "PD worker graph recapture state drifted",
        )
        if config.auto_bind_modules:
            loaded = sorted(service.endpoint.log.modules)
            require(
                all(name in sys.modules and config.is_module_allowed(name) for name in loaded),
                "PD runtime managed module set drifted",
            )
        else:
            loaded = sorted(name for name in config.allowed_modules if name in sys.modules)
            require(loaded == sorted(service.endpoint.log.modules), "PD loaded module set changed")
        require(
            type(connector).__name__ == "MooncakePullConnector"
            and callable(getattr(connector, "get_kv_transfer_quiescence", None)),
            "Mooncake pull observation unavailable",
        )
        state = {}
        if config.pd_role == "kv_consumer":
            state = connector.get_kv_transfer_quiescence(action, prefix)
        return dict(
            pid=os.getpid(),
            rank=self.rank,
            device=str(self.device),
            identity=asdict(service.endpoint.identity),
            modules=loaded,
            role=config.pd_role,
            engine_id=str(connector.engine_id),
            state=state,
        )


class PDHttpSide(NativeHttpVllmLab):
    """A role has a private UDS and no individual TCP inference endpoint."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, private_only=True, **kwargs)
        self.sequence = 0
        self.engine_id = None
        self.managed_modules: set[str] | None = None

    def _probe_openapi(self, deadline):
        super()._probe_openapi(deadline)
        _, spec = self._request_json("GET", "/openapi.json", deadline=deadline)
        paths = (spec or {}).get("paths", {})
        for route, names in (
            ("/pause", {"mode", "clear_cache"}),
            ("/reset_prefix_cache", {"reset_external"}),
        ):
            params = paths.get(route, {}).get("post", {}).get("parameters", [])
            if not names <= {p.get("name") for p in params if p.get("in") == "query"}:
                raise BoxError("restart_required", "PD requires explicit pause and connector reset")

    def _argv(self, env_path, uds_path):
        receipt_dir = uds_path.parent
        info = receipt_dir.lstat()
        if (
            not receipt_dir.is_absolute()
            or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise BoxError(
                "restart_required",
                "PD launch directory must be an absolute private 0700 directory",
            )
        transfer = dict(self.config.engine_args["kv_transfer_config"])
        extra = dict(transfer["kv_connector_extra_config"], pull_receipt_dir=str(receipt_dir))
        transfer["kv_connector_extra_config"] = extra
        args = dict(self.config.engine_args, kv_transfer_config=transfer)
        self.config = replace(self.config, engine_args=args)
        if env_path.is_file():
            bootstrap = write_bootstrap_dir(uds_path.parent)
            launch_doc = json.loads(env_path.read_text(encoding="utf-8"))
            launch_env = dict(launch_doc.get("env") or {})
            existing_pp = launch_env.get("PYTHONPATH", "")
            parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
            if str(bootstrap) not in parts:
                parts.insert(0, str(bootstrap))
            launch_env["PYTHONPATH"] = os.pathsep.join(parts)
            launch_env[SHIM_ENV] = "1"
            env_path.write_text(
                json.dumps({"env": launch_env}, separators=(",", ":")),
                encoding="utf-8",
            )
        argv = super()._argv(env_path, uds_path)
        if not self.config.prefix_caching_enabled:
            argv[argv.index("--disable-prefix-caching")] = "--no-enable-prefix-caching"
        return argv

    def workers(self, deadline, action="status", prefix=None):
        rows = self._collective_rpc(
            "box_pd_status",
            [action, prefix],
            deadline=deadline,
            cancellation=self._active_cancellation,
        )
        boot = self.startup["workers"]
        require(len(rows) == len(boot), "incomplete PD rank set")
        result = {}
        for row in rows:
            rank = row["rank"]
            expected_modules = (
                sorted(self.managed_modules)
                if self.managed_modules is not None
                else boot[rank]["managed_modules"]
            )
            require(
                type(rank) is int
                and 0 <= rank < len(boot)
                and rank not in result
                and all(row[k] == boot[rank][k] for k in ("pid", "device"))
                and row["identity"] == asdict(self._identity)
                and row["modules"] == expected_modules
                and row["role"] == self.config.pd_role
                and row["engine_id"] == self.engine_id,
                "PD worker identity mismatch",
            )
            state = row["state"]
            if self.config.pd_role == "kv_consumer":
                keys = (
                    "unfinished_tasks",
                    "pending_reads",
                    "finished_requests",
                    "invalid_block_ids",
                )
                require(
                    state["tp_rank"] == rank
                    and all(type(state[k]) is int and state[k] == 0 for k in keys),
                    "pending Mooncake READ",
                )
            result[rank] = state
        return result

    def pause(self, deadline):
        self._pause_and_quiesce(deadline, self._active_cancellation, allow_abort_escalation=False)
        if self.engine_id is not None:
            self.workers(deadline)
        # Keep wait and reset separate. A single pause(clear_cache=true) raises on a busy
        # connector before the controller can distinguish an outstanding ACK from expiry.
        path = Path(self._uds_path).parent / "pull.json"
        while True:
            path.unlink(missing_ok=True)
            status, result = self._request_json(
                "POST",
                "/reset_prefix_cache?reset_external=true",
                deadline=deadline,
                cancellation=self._active_cancellation,
            )
            require(status == 200 and path.is_file(), "missing independent PD scheduler receipt")
            proof = json.loads(path.read_bytes())
            require(
                proof["version"] == 1
                and type(proof["sequence"]) is int
                and proof["sequence"] > self.sequence
                and proof["role"] == self.config.pd_role
                and proof["engine_id"]
                and proof["failure"] is None
                and self.engine_id in (None, proof["engine_id"]),
                "invalid or failed PD barrier",
            )
            self.sequence, self.engine_id = proof["sequence"], proof["engine_id"]
            pending = proof["pending"]
            fields = {"send", "recv", "batch", "recv_info", "owned_blocks", "owners"}
            fields |= (
                {"done", "renewals"}
                if self.config.pd_role == "kv_consumer"
                else {"delayed", "renewed", "finished"}
            )
            require(
                set(pending) == fields and all(type(v) is int and v >= 0 for v in pending.values()),
                "incomplete PD scheduler counters",
            )
            if proof["clean"] is True and not any(pending.values()) and result["success"] is True:
                return proof
            sleep(min(0.05, _remaining(deadline, self._active_cancellation)))

    def resume(self, deadline):
        self._resume(deadline, self._active_cancellation)

    def healthy(self):
        return (
            not self.isolated
            and self._process.poll() is None
            and self._verify_http_domain(
                (self._process.pid, *(w["pid"] for w in self.startup["workers"]))
            )
        )
