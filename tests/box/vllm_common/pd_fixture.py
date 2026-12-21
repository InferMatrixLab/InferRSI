"""Synthetic Mooncake metadata for two independent HTTP fixture processes."""

import json
import os
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

from native_fixture import AscendExtension

from inferrsi.box.repos.vllm_ascend.pd import PDConfig


class PDService:
    def __init__(self, transfer):
        self.role = os.environ["BOX_PD_ROLE"] = transfer["kv_role"]
        self.directory = Path(transfer["kv_connector_extra_config"]["pull_receipt_dir"])
        self.producer = self.role == "kv_producer"
        self.requests = {}

    def publish(self, number):
        fields = ["batch", "send", "recv", "recv_info", "owners", "owned_blocks"]
        fields += ["delayed", "renewed", "finished"] if self.producer else ["done", "renewals"]
        (self.directory / "pull.json").write_text(
            json.dumps(
                dict(
                    version=1,
                    sequence=number,
                    engine_id=self.role,
                    role=self.role,
                    failure=None,
                    pending=dict.fromkeys(fields, 0),
                    requests=self.requests,
                    clean=True,
                )
            )
        )

    def infer(self, request):
        prefix = f"cmpl-{request['request_id']}-0"
        if self.producer:
            key = prefix + "-abcd0001"
            self.requests[key] = dict(finished_sending=True, offered_blocks=1)
            return dict(
                kv_transfer_params=dict(
                    remote_block_ids=[[1]],
                    remote_request_id=key,
                    remote_engine_id=self.role,
                    remote_host="localhost",
                    remote_port=12345,
                    do_remote_prefill=True,
                )
            )
        self.requests[prefix + "-abcd0002"] = dict(
            remote_request_id=request["kv_transfer_params"]["remote_request_id"],
            failed=False,
            external_tokens=4,
            consumed=True,
            status="FINISHED_STOPPED",
        )
        return {}


class PDWorker(AscendExtension):
    box_config_cls = PDConfig

    def __init__(self, caching, rank):
        super().__init__(caching, rank)
        self.role = os.environ["BOX_PD_ROLE"]
        self.shared = import_module("vllm_ascend.shared")
        side = "prefill" if self.role == "kv_producer" else "decode"
        self.local = import_module("vllm_ascend." + side)

    def infer(self, index, sparse, graph_size):
        return self.shared.render(self.local.render(index))

    def box_pd_status(self, action, prefix):
        service = self.box_service
        service.verify_runtime()
        state = dict(
            tp_rank=self.rank,
            unfinished_tasks=0,
            pending_reads=0,
            finished_requests=0,
            invalid_block_ids=0,
        )
        if action == "finish":
            state["kv_handoff_witness"] = [
                dict(
                    request_id=prefix + "-abcd0002",
                    remote_request_id=prefix + "-abcd0001",
                    bytes_transferred=512,
                    remote_engine_id="kv_producer",
                    failed=False,
                    tp_rank=self.rank,
                    num_blocks=1,
                )
            ]
        return dict(
            pid=os.getpid(),
            rank=self.rank,
            device=str(self.device),
            identity=asdict(service.endpoint.identity),
            modules=sorted(service.endpoint.log.modules),
            role=self.role,
            engine_id=self.role,
            state=state,
        )
