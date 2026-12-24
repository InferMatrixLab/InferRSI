"""Stall one owned worker only for the verifier's named fault request."""

import json
import os
from pathlib import Path
from time import monotonic, sleep

if os.environ.get("VLLM_SERVER_DEV_MODE") == "1" and os.environ.get("BOX_TEST_RANK_STALL") == "1":
    from inferrsi.box.protocol import Command
    from inferrsi.box.repos.vllm_common.worker_base import WorkerService

    commit = WorkerService.group_commit

    def stall_one_rank(self, data, cache_cleared):
        command = data if isinstance(data, Command) else Command.parse(data)
        if (
            self.worker.rank == 2
            and command.operation == "install"
            and command.payload.get("patch_id") == "one-rank-timeout"
        ):
            marker = Path("/result/output/rank-timeout.json")
            marker.write_text(json.dumps({"rank": self.worker.rank, "pid": os.getpid()}) + "\n")
            sleep(max(0.0, command.deadline - monotonic()) + 0.5)
        return commit(self, data, cache_cleared)

    WorkerService.group_commit = stall_one_rank
