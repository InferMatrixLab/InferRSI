"""Exercise the real qualification lifecycle with independent CPU actor threads."""

import asyncio
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from types import ModuleType, SimpleNamespace

import pytest
from ascend_config_cpu import CpuConfigLab
from run_ascend_config_qualification import qualify, read_plan
from test_ascend_config import Scheduler, reset_core, reset_executor, reset_worker

from inferrsi.box.group_protocol import GroupCommand
from inferrsi.box.repos.vllm_ascend import ConfigProfile
from inferrsi.box.repos.vllm_ascend.admission_qualification import (
    PROMPTS,
    QUEUED,
    SIZE,
    WORKLOAD,
    AdmissionWitness,
    admission_request,
    core_admission,
    participant_admission,
)
from inferrsi.box.repos.vllm_ascend.group_profile import DISTRIBUTIONS
from inferrsi.box.repos.vllm_ascend.group_runtime import Frontend


class PauseState(Enum):
    UNPAUSED = 0
    PAUSED_ALL = 1
    PAUSED_NEW = 2


class CpuAdmissionScheduler(Scheduler):
    pause_state = PauseState.UNPAUSED
    admitted_limit = None

    def schedule(self):
        count = self.max_num_active_reqs if self.admitted_limit is None else self.admitted_limit
        batch = self.waiting[:count]
        self.waiting = self.waiting[len(batch) :]
        self.running.extend(batch)
        return SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id=request.request_id) for request in batch]
        )


class Rank:
    def sample(self, input_batch):
        return list(input_batch.req_ids)


class Collector:
    def __init__(self, issued, index):
        self.request_id = issued + "-abcdef12"
        self.issued = issued
        self.index = index
        self.finished = False
        self.closed = False

    async def get(self):
        assert self.finished
        return SimpleNamespace(
            request_id=self.issued,
            finished=True,
            outputs=[SimpleNamespace(token_ids=[self.index], text="output", weight_versions=None)],
        )

    def close(self):
        self.closed = True


class Engine:
    def __init__(self, lab):
        self.lab = lab
        self.endpoint = lab.service.endpoint
        self.scheduler = lab.core.scheduler
        self.collectors = {}
        self.resume_calls = self.submitted = 0
        self.engine_core = SimpleNamespace(call_utility_async=self.utility)

    async def utility(self, method, frame):
        from inferrsi.box.group_protocol import GROUP_SCHEMA_VERSION
        from inferrsi.box.protocol import decode

        request = decode(frame, schema_version=GROUP_SCHEMA_VERSION)
        command = GroupCommand.parse(request["data"].encode("ascii"))
        assert request["instance_id"] == self.endpoint.identity.instance_id
        return self.lab.core_thread.submit(
            core_admission, self.lab.service, command, request["action"], request["output"]
        ).result()

    def get_num_unfinished_requests(self):
        return sum(not item.finished for item in self.collectors.values())

    async def is_paused(self):
        return self.scheduler.pause_state is not PauseState.UNPAUSED

    async def pause_generation(self, *, mode, clear_cache):
        assert not clear_cache
        assert mode in {"keep", "wait"}
        self.lab.paused = True
        self.scheduler.pause_state = (
            PauseState.PAUSED_ALL if mode == "keep" else PauseState.PAUSED_NEW
        )

    async def add_request(self, issued, prompt, params):
        assert prompt == PROMPTS[self.submitted]
        collector = Collector(issued, self.submitted)
        self.collectors[collector.request_id] = collector
        self.submitted += 1
        if self.lab.fault != "incomplete-queue" or self.submitted != SIZE:
            request = SimpleNamespace(request_id=collector.request_id)
            self.scheduler.requests[request.request_id] = request
            self.scheduler.waiting.append(request)
        return collector

    async def resume_generation(self):
        self.resume_calls += 1
        self.lab.paused = False
        self.scheduler.pause_state = PauseState.UNPAUSED
        if self.scheduler.waiting:
            self.lab.core_thread.submit(self.run).result()

    def run(self):
        while self.scheduler.waiting:
            output = self.scheduler.schedule()
            ids = [request.req_id for request in output.scheduled_new_reqs]
            for index, (_, thread, rank, _) in enumerate(self.lab.ranks):
                observed = ids
                if self.lab.fault == "unrelated-sample" and index == 1:
                    observed = [*ids, "unrelated"]
                if self.lab.fault == "partial-sample" and index == 1:
                    observed = ids[:1]
                thread.submit(rank.sample, SimpleNamespace(req_ids=observed)).result()
            for rid in ids:
                self.collectors[rid].finished = True
                del self.scheduler.requests[rid]
            self.scheduler.running.clear()


class CoreProxy:
    def __init__(self, lab):
        self.lab = lab

    def __getattr__(self, key):
        return getattr(self.lab.core, key)

    @property
    def reject_new_requests(self):
        return self.scheduler.pause_state is PauseState.PAUSED_NEW

    def collective_rpc(self, method, timeout, args):
        if method != "inferrsi_box_admission":
            return self.lab.core.collective_rpc(method, timeout, args)
        command, stage, output = args
        assert stage != QUEUED
        parsed = GroupCommand.parse(command)
        rows = [
            thread.submit(participant_admission, endpoint, witness, parsed, stage, output).result()
            for endpoint, thread, _, witness in self.lab.ranks
        ]
        return rows[:1] if self.lab.fault == "missing-rank" else rows


class AdmissionLab(CpuConfigLab):
    def __init__(self, cap):
        super().__init__(
            ConfigProfile(8, cap),
            CpuAdmissionScheduler,
            None,
            None,
            reset_core,
            reset_executor,
            reset_worker,
            lambda _: True,
        )
        self.profile.qualify_admission = True
        self.ranks = []
        self.core_thread = None
        self.startup = self.cleanup_proof = None
        self.engine = None

    def start(self, deadline):
        identity, members = super().start(deadline)
        self.service.core = CoreProxy(self)
        self.service.state = self.service.endpoint._state
        scheduler = self.core.scheduler
        self.service.admission = AdmissionWitness(scheduler, CpuAdmissionScheduler.schedule, "core")
        self.core_thread = ThreadPoolExecutor(1)
        self.ranks = []
        for endpoint in self.endpoints.values():
            rank = Rank()
            witness = AdmissionWitness(rank, Rank.sample, "worker")
            self.ranks.append((endpoint, ThreadPoolExecutor(1), rank, witness))
        self.startup = {"identity": identity.instance_id}
        return identity, members

    def box(self, timeout=5):
        return super().box()

    def exchange(self, data, deadline, cancellation):
        command = GroupCommand.parse(data)
        if admission_request(command):
            self.engine = Engine(self)
            members = [self.service.endpoint.member, *self.service.workers.values()]
            frontend = Frontend(
                self.engine,
                object(),
                self.service.endpoint.identity,
                members,
                qualify_admission=True,
            )
            return asyncio.run(frontend.exchange(command))
        return super().exchange(data, deadline, cancellation)

    def cleanup(self, deadline):
        if self.core_thread is not None:
            self.core_thread.shutdown()
            self.core_thread = None
        for _, thread, _, _ in self.ranks:
            thread.shutdown()
        self.ranks.clear()
        clean = super().cleanup(deadline)
        self.cleanup_proof = {"domain_empty": clean}
        return clean


@pytest.fixture(autouse=True)
def pause_state(monkeypatch):
    interface = ModuleType("vllm.v1.core.sched.interface")
    interface.PauseState = PauseState
    monkeypatch.setitem(sys.modules, interface.__name__, interface)


def test_device_runner_with_cpu_participants(monkeypatch):
    labs = []

    def make_lab(args, plan, cap, arm):
        if labs:
            # A cold instance may start only after the hot family is closed.
            assert labs[-1].closed
        lab = AdmissionLab(cap)
        labs.append(lab)
        return lab

    monkeypatch.setattr("run_ascend_config_qualification.make_lab", make_lab)
    evidence = {}
    qualify(SimpleNamespace(timeout=5), {"parent_cap": 3, "target_cap": 1}, evidence)
    assert [
        row["details"]["peak_running"]
        for row in (
            evidence["hot"]["baseline"],
            evidence["hot"]["candidate"],
            evidence["hot"]["restored"],
            evidence["cold"]["target"],
        )
    ] == [3, 1, 3, 1]
    assert evidence["comparison"] == {"restored_matches_baseline": True, "hot_matches_cold": True}
    assert len(labs) == 2 and all(lab.closed and not lab.native_resets for lab in labs)
    for receipt in [evidence["hot"]["candidate"], evidence["cold"]["target"]]:
        details = receipt["details"]
        ids = [item["internal_id"] for item in details["outputs"]]
        assert details["participants"]["core"]["details"]["queued_ids"] == ids
        for rank in ("worker-0", "worker-1"):
            assert set(details["participants"][rank]["details"]["samples"]) == set(ids)
    assert all(
        collector.closed and collector.finished
        for lab in labs
        for collector in lab.engine.collectors.values()
    )


@pytest.mark.parametrize(
    ("fault", "resumes"),
    [
        ("incomplete-queue", 0),
        ("missing-rank", 0),
        ("unrelated-sample", 1),
        ("partial-sample", 1),
        ("under-admits", 1),
    ],
)
def test_unproven_qualification_closes_group(fault, resumes):
    lab = AdmissionLab(3)
    box = lab.box()
    try:
        lab.fault = fault
        if fault == "under-admits":
            lab.core.scheduler.admitted_limit = 1
        result = box.check(WORKLOAD)
        assert result["code"] == "in_doubt", result
        assert box.isolated and lab.paused
        assert lab.engine.resume_calls == resumes
        assert all(collector.closed for collector in lab.engine.collectors.values())
    finally:
        assert box.close()


def test_fixed_cohort_and_explicit_enrollment():
    lab = AdmissionLab(3)
    box = lab.box()
    try:
        assert box.check(WORKLOAD, {"prompts": ["outside fixture"]})["code"] == "invalid_request"
        lab.profile.qualify_admission = False
        assert box.check(WORKLOAD)["code"] == "restart_required"
        assert lab.engine is None and not box.isolated
    finally:
        assert box.close()


def test_runner_plan_requires_exact_pin_and_distinct_caps(tmp_path):
    path = tmp_path / "plan.json"
    plan = {
        "device_name": "Test Ascend",
        "versions": dict.fromkeys(DISTRIBUTIONS, "test"),
        "runner_slots": 8,
        "parent_cap": 3,
        "target_cap": 1,
        "engine_options": {"max_model_len": 128, "max_num_batched_tokens": 256},
    }

    def write(value):
        raw = json.dumps(value).encode()
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    pin = write(plan)
    assert read_plan(path, pin) == plan
    with pytest.raises(ValueError, match="plan SHA-256 differs"):
        read_plan(path, "0" * 64)
    invalid = write({**plan, "target_cap": SIZE})
    with pytest.raises(ValueError, match="caps below the cohort size"):
        read_plan(path, invalid)
