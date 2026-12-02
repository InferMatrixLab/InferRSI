"""Unified Box Lab for a vLLM-Ascend frontend inside an owned process domain."""

from __future__ import annotations

import sys
from collections.abc import Callable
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
        self._launch([sys.executable, "-m", self._runtime_module, str(launch_config)])

        def accept(value: dict[str, Any]) -> Identity:
            if value.get("pid") != self._process.pid or self._process.poll() is not None:
                raise BoxError("in_doubt", "frontend readiness has the wrong process owner")
            self._raise_if_error(value)
            worker = value["worker"]
            if not self._verify_worker(
                worker, expected, rank=0, device_prefix="npu"
            ) or not self._verify_domain(
                (self._process.pid, worker.get("pid")),
                distinct=self._require_distinct_worker_pid,
            ):
                raise BoxError("in_doubt", "startup did not prove the owned NPU worker")
            self._record_startup(value, worker, self._owner["process_group_id"])
            return expected

        return self._wait_ready(
            launch_config.with_name("ready.json"),
            deadline,
            accept,
            timeout_reason="owned frontend failed to prove readiness",
        )
