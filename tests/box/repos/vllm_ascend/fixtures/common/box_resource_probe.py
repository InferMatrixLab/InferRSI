"""Sample live per-worker NPU allocator only at named resource boundaries."""

import json
import os
from pathlib import Path
from time import time_ns


def install_resource_probe():
    if (
        os.environ.get("VLLM_SERVER_DEV_MODE") != "1"
        or os.environ.get("BOX_TEST_RESOURCE") != "1"
    ):
        return
    from inferrsi.box.protocol import Command
    from inferrsi.box.repos.vllm_common.worker_base import WorkerService

    original = WorkerService.group_finalize

    def finalize(self, data):
        result = original(self, data)
        command = data if isinstance(data, Command) else Command.parse(data)
        patch = command.payload.get("patch_id")
        if (
            self.role == "worker"
            and command.operation in {"install", "uninstall"}
            and isinstance(patch, str)
            and patch.startswith("resource-")
        ):
            import torch

            device = self.worker.device
            payload = {
                "rank": self.worker.rank,
                "pid": os.getpid(),
                "utc_ns": time_ns(),
                "patch": patch,
                "operation": command.operation,
                "transaction_id": command.transaction_id,
                "allocated_bytes": torch.npu.memory_allocated(device),
                "reserved_bytes": torch.npu.memory_reserved(device),
            }
            path = Path(f"/result/output/resource-rank-{self.worker.rank}.jsonl")
            with path.open("a") as stream:
                stream.write(json.dumps(payload) + "\n")
        return result

    WorkerService.group_finalize = finalize
