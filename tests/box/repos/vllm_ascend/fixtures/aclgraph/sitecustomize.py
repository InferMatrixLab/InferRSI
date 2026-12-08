"""Inject one rank failure only after its selected native capture has completed."""

import json
import os
from pathlib import Path

if os.environ.get("VLLM_SERVER_DEV_MODE") == "1" and os.environ.get("BOX_TEST_GRAPH_FAULT") == "1":
    from inferrsi.box.protocol import BoxError
    from inferrsi.box.repos.vllm_common.recapture import Recapture

    rebuild = Recapture.rebuild

    def report_lost_rank_capture(self, descriptors, targets, deadline):
        proof = rebuild(self, descriptors, targets, deadline)
        if proof["captured_sizes"] == [2]:
            import torch

            rank = torch.npu.current_device()
            if rank == 2:
                marker = Path("/result/output/aclgraph-rank-fault.json")
                marker.write_text(
                    json.dumps(
                        {"rank": rank, "pid": os.getpid(), "after_capture": True, "proof": proof}
                    )
                    + "\n"
                )
                raise BoxError("rebuild_failed", "synthetic after-capture worker failure")
        return proof

    Recapture.rebuild = report_lost_rank_capture
