"""Unified Box Lab for a vLLM-Ascend frontend inside an owned process domain."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from time import monotonic, sleep
from typing import Any

from ...protocol import BoxError, Identity
from ..vllm_common.owned import OwnedLab
from .config import VllmAscendConfig


class VllmAscendLab(OwnedLab):
    """Implement ``inferrsi.box.control.Lab`` for an owned vLLM-Ascend process domain.

    ``launch(argv, launch_number)`` is a context manager exposing the frontend process
    and its ownership receipt (including ``process_group_id`` and ``domain_empty`` on exit).
    """

    def __init__(
        self,
        config: VllmAscendConfig,
        lease_id: str,
        launch: Callable[[list[str], int], Any],
        *,
        runtime_module: str = "inferrsi.box.repos.vllm_ascend.runtime",
        require_distinct_worker_pid: bool = True,
    ):
        super().__init__(config, lease_id, launch)
        self._runtime_module = runtime_module
        self._require_distinct_worker_pid = require_distinct_worker_pid

    def start(self, deadline: float) -> Identity:
        expected, launch_config = self._prepare("npu-0")
        ready = launch_config.with_name("ready.json")
        self._launch([sys.executable, "-m", self._runtime_module, str(launch_config)])
        while monotonic() < deadline:
            if ready.is_file():
                value = json.loads(ready.read_text(encoding="utf-8"))
                if value.get("pid") != self._process.pid or self._process.poll() is not None:
                    raise BoxError("in_doubt", "frontend readiness has the wrong process owner")
                if "error" in value:
                    raise BoxError(value["error"]["code"], value["error"]["reason"])
                worker = value["worker"]
                process_group = self._owner.get("process_group_id")
                worker_pid = worker.get("pid")
                distinct_ok = (
                    worker_pid != self._process.pid if self._require_distinct_worker_pid else True
                )
                if (
                    Identity.parse(worker["identity"]) != expected
                    or worker.get("rank") != 0
                    or not isinstance(worker.get("device"), str)
                    or not worker["device"].startswith("npu")
                    or type(worker.get("device_sync_sequence")) is not int
                    or worker["device_sync_sequence"] < 1
                    or worker.get("prefix_cache_enabled") is not self.config.prefix_caching_enabled
                    or type(worker_pid) is not int
                    or worker_pid <= 0
                    or not distinct_ok
                    or process_group != self._process.pid
                    or os.getpgid(self._process.pid) != process_group
                    or os.getpgid(worker_pid) != process_group
                    or not self._socket.is_socket()
                ):
                    raise BoxError("in_doubt", "startup did not prove the owned NPU worker")
                self._record_startup(value, worker, process_group)
                return expected
            if self._process.poll() is not None:
                break
            sleep(0.02)
        raise BoxError("in_doubt", "owned frontend failed to prove readiness")
