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


if os.environ.get("VLLM_SERVER_DEV_MODE") == "1" and os.environ.get("BOX_TEST_TRITON_TRACE") == "1":
    from triton.runtime.jit import JITFunction

    compile_kernel = JITFunction._do_compile

    def trace_kernel_compile(self, key, signature, device, constexprs, options, attrs, warmup):
        kernel = compile_kernel(self, key, signature, device, constexprs, options, attrs, warmup)
        if (
            self.fn.__module__ == "vllm_ascend.models.hy_v4_flash.ihc"
            and self.fn.__name__ == "_ihc_post_kernel"
        ):
            pid = os.getpid()
            out = Path(f"/result/output/triton-compile-{pid}.jsonl")
            event = {
                "pid": pid,
                "device": device if isinstance(device, int) else getattr(device, "index", None),
                "warmup": bool(warmup),
            }
            with out.open("a") as stream:
                stream.write(json.dumps(event) + "\n")
        return kernel

    JITFunction._do_compile = trace_kernel_compile


from box_resource_probe import install_resource_probe

install_resource_probe()

if os.environ.get("BOX_TEST_EP_PROBE") == "1":
    from ep_route_probe import install_probe

    install_probe()
