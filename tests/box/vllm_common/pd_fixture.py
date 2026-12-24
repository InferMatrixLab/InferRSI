"""Synthetic Mooncake metadata for two independent HTTP fixture processes."""

import json
import os
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

from native_fixture import Captured, FakeGraphEngine, FakeNPU, FakeWorker

from inferrsi.box.repos.vllm_ascend.backend import AscendDeviceBackend
from inferrsi.box.repos.vllm_ascend.pd import PDConfig, PDWorkerExtension
from inferrsi.box.repos.vllm_common.recapture import Recapture


class PDService:
    def __init__(self, transfer):
        self.role = os.environ["BOX_PD_ROLE"] = transfer["kv_role"]
        kv_port = transfer.get("kv_port")
        self.engine_id = os.environ["BOX_PD_ENGINE_ID"] = (
            f"{self.role}-{kv_port}" if kv_port is not None else self.role
        )
        self.directory = Path(transfer["kv_connector_extra_config"]["pull_receipt_dir"])
        os.environ["BOX_PD_RECEIPT_DIR"] = str(self.directory)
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
                    engine_id=self.engine_id,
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
                    remote_engine_id=self.engine_id,
                    remote_host="localhost",
                    remote_port=12345,
                    do_remote_prefill=True,
                )
            )
        kv = request["kv_transfer_params"]
        self.requests[prefix + "-abcd0002"] = dict(
            remote_request_id=kv["remote_request_id"],
            failed=False,
            external_tokens=4,
            consumed=True,
            status="FINISHED_STOPPED",
        )
        (self.directory / f"handoff-{prefix}.json").write_text(
            json.dumps(
                {
                    "remote_request_id": kv["remote_request_id"],
                    "remote_engine_id": kv["remote_engine_id"],
                }
            )
        )
        return {}


class FakePDGraphEngine(FakeGraphEngine):
    def capture(self, desc):
        offset = self.worker.shared.render(self.worker.local.render(0))
        self.manager.graphs[desc] = Captured(offset)
        self.params.events[desc.num_tokens].append(object())
        self.manager._graphs_captured = True
        if self.failure is not None:
            raise self.failure


class FakeAscendPDBackend(AscendDeviceBackend):
    def __init__(self):
        super().__init__(npu=FakeNPU(), verify_profile=lambda: None)

    def graph_recapture(self, worker, config):
        if config.effective_engine_args()["enforce_eager"]:
            return None
        if os.environ.get("BOX_PD_GRAPH_FAULT") == "silent_eager":
            return None
        worker.graph_engine = FakePDGraphEngine(self, worker, config)
        return Recapture(worker.graph_engine)

    @property
    def npu(self):
        return type(
            "_FakeGraphNPU",
            (),
            {
                "device": self._npu.device,
                "current_device": self._npu.current_device,
                "graph_pool_handle": staticmethod(object),
                "empty_cache": staticmethod(lambda: None),
            },
        )()


class PDWorker(FakeWorker, PDWorkerExtension):
    box_backend = FakeAscendPDBackend()
    box_config_cls = PDConfig

    def __init__(self, caching, rank):
        super().__init__(caching, rank)
        self.role = os.environ["BOX_PD_ROLE"]
        self.engine_id = os.environ.get("BOX_PD_ENGINE_ID", self.role)
        receipt_dir = os.environ.get("BOX_PD_RECEIPT_DIR")
        self.receipt_dir = Path(receipt_dir) if receipt_dir else None
        self.shared = import_module("vllm_ascend.shared")
        side = "prefill" if self.role == "kv_producer" else "decode"
        self.local = import_module("vllm_ascend." + side)

    def box_boot(self, *args):
        reply = super().box_boot(*args)
        if "error" in reply:
            return reply
        if (
            os.environ.get("BOX_PD_GRAPH_FAULT") == "capture"
            and self.rank == 1
            and hasattr(self, "graph_engine")
        ):
            commit = self.box_service.group_commit

            def capture_fault(data, cache_cleared):
                self.graph_engine.failure = RuntimeError("decode ACLGraph capture failed")
                try:
                    return commit(data, cache_cleared)
                finally:
                    self.graph_engine.failure = None

            self.box_service.group_commit = capture_fault
        return reply

    def infer(self, index, sparse, graph_size):
        if graph_size and hasattr(self, "graph_engine"):
            manager = self.graph_engine.manager
            desc = manager.dispatch(graph_size, graph_size)
            if desc.cg_mode == "FULL":
                return index + manager.run_fullgraph(desc)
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
            remote_req_id = prefix + "-abcd0001"
            remote_engine_id = "kv_producer"
            if self.receipt_dir is not None:
                handoff_path = self.receipt_dir / f"handoff-{prefix}.json"
                if handoff_path.is_file():
                    meta = json.loads(handoff_path.read_text())
                    remote_req_id = meta["remote_request_id"]
                    remote_engine_id = meta["remote_engine_id"]
            state["kv_handoff_witness"] = [
                dict(
                    request_id=prefix + "-abcd0002",
                    remote_request_id=remote_req_id,
                    bytes_transferred=512,
                    remote_engine_id=remote_engine_id,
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
            engine_id=self.engine_id,
            state=state,
        )
