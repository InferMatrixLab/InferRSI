"""Positive and negative transaction paths across three real subprocesses."""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

import pytest

from inferrsi.box.group_control import GroupBox
from inferrsi.box.group_protocol import CompoundPatch, GroupCommand, Member, ScopedPatch
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, Identity, encode

ROOT = Path(__file__).resolve().parents[3]
MEMBERS = {"core": "core", "worker-0": "worker", "worker-1": "worker"}


class ProcessLab:
    def __init__(self, fault=None):
        self.fault = fault
        self.processes = {}
        self.paused = False
        self.resumes = 0

    def start(self, deadline):
        identity = Identity(uuid4().hex, "cpu-lease", "cpu-group", 0, uuid4().hex)
        fixture = Path(__file__).with_name("process.py")
        members = []
        for rank, (key, role) in enumerate(MEMBERS.items(), start=-1):
            config = asdict(identity)
            payload = {
                "participant": key,
                "role": role,
                "identity": config,
                "rank": rank,
                "layout": f"fixture-layout:{rank}",
                "fail_apply": self.fault in {"partial-write", "rollback-missing"} and rank == 1,
                "fail_sync": self.fault == "sync" and rank == 1,
            }
            self.processes[key] = process = subprocess.Popen(
                [sys.executable, str(fixture), json.dumps(payload)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            )
            members.append(Member.parse(json.loads(process.stdout.readline())))
        if self.fault == "duplicate-startup-rank":
            members[-1].proof["rank"] = members[-2].proof["rank"]
        return identity, members

    def cleanup(self, deadline):
        for proc in self.processes.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in self.processes.values():
            proc.wait(timeout=max(0.1, deadline - monotonic()))
            proc.stdin.close()
            proc.stdout.close()
        self.processes.clear()
        self.paused = False
        return True

    def _rows(self, data):
        for proc in self.processes.values():
            proc.stdin.write(data + b"\n")
            proc.stdin.flush()
        return [json.loads(proc.stdout.readline()) for proc in self.processes.values()]

    def audit(self):
        return dict(zip(MEMBERS, self._rows(b"audit"), strict=True))

    def exchange(self, data, deadline, cancellation):
        command = GroupCommand.parse(data)
        if command.phase == "prepare":
            self.paused = True
        if command.operation == "check":
            assert not self.paused
        rows = self._rows(data)
        if command.operation == "check":
            if self.fault == "missing-internal-id":
                for row in rows:
                    row["details"].pop("internal_id")
            elif self.fault in {"unregistered-witness", "wrong-binding"}:
                targets = rows[-1]["details"]["witnesses"]
                if self.fault == "unregistered-witness":
                    targets["other:target"] = targets.pop(next(iter(targets)))
                else:
                    targets[next(iter(targets))]["code_hash"] = "0" * 64
        if command.phase == "prepare":
            if self.fault == "wrong-rank":
                rows[-1]["member"]["proof"]["rank"] = 12
            elif self.fault == "wrong-phase":
                rows[-1]["phase"] = "apply"
            elif self.fault == "wrong-transaction":
                rows[-1]["transaction_id"] = "unrelated-transaction"
            elif self.fault == "duplicate":
                rows[-1] = rows[0]
            elif self.fault == "missing":
                rows.pop()
        if command.operation == "source" and self.fault == "source-omitted":
            rows[-1]["details"].pop("source", None)
        if command.phase == "commit" and self.fault == "cancelled-commit":
            cancellation.set()
        if command.phase == "apply" and self.fault == "late":
            assert all(row["code"] == "ok" for row in rows)
            sleep(max(0, deadline - monotonic()) + 0.005)
        if command.phase == "rollback" and self.fault == "rollback-missing":
            rows.pop()
        return [encode(row) for row in rows]

    def resume(self, command, cancellation):
        assert self.paused
        self.paused = False
        self.resumes += 1


@pytest.fixture
def lab_factory():
    labs = []

    def make(fault=None):
        lab = ProcessLab(fault)
        labs.append(lab)
        return lab, GroupBox(lab, MEMBERS, timeout=2)

    yield make
    for lab in labs:
        if lab.processes:
            lab.cleanup(monotonic() + 2)


def patch_for(box, *, base=None, patch_id="candidate", roles=("core", "worker")):
    identity = box.identity
    parts = []
    for role in roles:
        module = f"{role}_target"
        observed = box.source(module)["details"]
        source = observed["source"].replace("+ 1", "+ 3").replace("* 2", "* 3")
        parts.append(
            ScopedPatch(
                role,
                PatchSpec(
                    patch_id,
                    module,
                    identity.instance_id,
                    identity.generation,
                    base or observed["source_hash"],
                    ("transform",),
                    source,
                ),
            )
        )
    return CompoundPatch(tuple(parts))


def test_role_scoped_and_compound_transactions(lab_factory):
    lab, box = lab_factory()
    processes = {proc.pid for proc in lab.processes.values()}
    assert len(processes) == 3 and os.getpid() not in processes
    baseline = box.check("transform", 10)["details"]
    assert baseline["output"] == 11
    assert [p["output"] for p in baseline["participants"].values()] == [11, 20, 20]
    patch = patch_for(box)
    receipt = box.install(patch, operation_id="compound")
    assert receipt["code"] == "ok", receipt
    assert receipt == box.install(patch, operation_id="compound")
    check = box.check("transform", 10, operation_id="request")
    assert check["details"]["output"] == 13
    assert box.accept_evidence(check)
    witnesses = check["details"]["participants"]
    assert [p["output"] for p in witnesses.values()] == [13, 30, 30]
    assert all(
        p["witnesses"][f"{MEMBERS[member]}_target:transform"]["calls"] == 1
        for member, p in witnesses.items()
    )
    activation = receipt["identity"]["activation_id"]
    assert {proof["activation"] for proof in lab.audit().values()} == {activation}
    assert box.reset()["details"]["patch_stack"] == ["candidate"]
    assert not box.accept_evidence(check)
    assert box.uninstall()["code"] == "ok"
    assert box.check("transform", 10)["details"]["output"] == 11
    assert box.install(patch_for(box, roles=("core",)))["code"] == "ok"
    assert [p["transform"] for p in lab.audit().values()] == [13, 20, 20]
    assert box.uninstall()["code"] == "ok"
    assert box.install(patch_for(box, roles=("worker",)))["code"] == "ok"
    assert [p["transform"] for p in lab.audit().values()] == [11, 30, 30]
    assert box.reset("respawn")["code"] == "ok"
    assert {proc.pid for proc in lab.processes.values()}.isdisjoint(processes)
    assert box.check("transform", 10)["details"]["output"] == 11


def test_clean_rejections_preserve_warm_cache(lab_factory):
    lab, box = lab_factory()
    identity = box.identity
    before = lab.audit()
    assert box.install(patch_for(box, base="stale"))["code"] == "base_mismatch"
    assert box.uninstall("absent")["code"] == "unknown_patch"
    assert box.identity == identity
    assert lab.audit() == before
    assert not lab.paused


@pytest.mark.parametrize(
    "fault", ["wrong-rank", "wrong-phase", "wrong-transaction", "duplicate", "missing", "sync"]
)
def test_unproven_prepare_preserves_cache_and_isolates(lab_factory, fault):
    lab, box = lab_factory(fault)
    before = lab.audit()
    receipt = box.install(patch_for(box))
    assert receipt["code"] == "in_doubt", receipt
    assert lab.audit() == before
    assert box.isolated and lab.paused and lab.resumes == 0


def test_partial_write_requires_complete_independent_rollback(lab_factory):
    lab, box = lab_factory("partial-write")
    receipt = box.install(patch_for(box))
    assert receipt["code"] == "rolled_back", receipt
    assert len(receipt["details"]["participants"]) == 3
    assert all(row["phase"] == "rollback" for row in receipt["details"]["participants"].values())
    assert all(
        row["details"]["restored_request_state"]
        for row in receipt["details"]["participants"].values()
    )
    assert not lab.paused and not box.isolated
    assert [p["transform"] for p in lab.audit().values()] == [11, 20, 20]
    assert all(p["cache"] == [] for p in lab.audit().values())
    assert box.check("transform", 10)["details"]["output"] == 11


@pytest.mark.parametrize("fault", ["late", "rollback-missing"])
def test_unproven_apply_or_recovery_keeps_group_closed(lab_factory, fault):
    lab, box = lab_factory(fault)
    previous = asdict(box.identity)
    receipt = box.install(patch_for(box))
    assert receipt["code"] == "in_doubt"
    assert asdict(box.identity) == previous
    assert lab.paused and box.check("transform", 10)["code"] == "in_doubt"
    if fault == "late":
        (late,) = box.diagnostics
        assert late["phase"] == "apply" and set(late["results"].values()) == {"ok"}
    assert box.reset("respawn")["code"] == "ok"
    assert box.identity.instance_id != previous["instance_id"]
    assert not lab.paused


def test_startup_refuses_duplicate_worker_ranks():
    lab = ProcessLab("duplicate-startup-rank")
    with pytest.raises(BoxError, match="distinct process and rank"):
        GroupBox(lab, MEMBERS, timeout=2)
    assert not lab.processes


@pytest.mark.parametrize("fault", ["missing-internal-id", "unregistered-witness", "wrong-binding"])
def test_check_fails_closed_on_missing_identity_or_wrong_binding(lab_factory, fault):
    lab, box = lab_factory(fault)
    receipt = box.check("transform", 10)
    assert receipt["code"] == "in_doubt"
    assert not box.accept_evidence(receipt)
    assert box.isolated and lab.resumes == 0


def test_source_requires_every_registered_owner(lab_factory):
    _, box = lab_factory("source-omitted")
    assert box.source("worker_target")["code"] == "in_doubt"


def test_cancelled_commit_stays_closed(lab_factory):
    lab, box = lab_factory("cancelled-commit")
    previous = box.identity
    receipt = box.install(patch_for(box), cancellation=Event())
    assert receipt["code"] == "in_doubt"
    assert box.identity == previous
    assert lab.paused and lab.resumes == 0
    assert box.diagnostics[0]["phase"] == "commit"


def test_core_weight_version_body_reaches_check_output(lab_factory):
    from inferrsi.box.repos.vllm_ascend.group_profile import CORE_TARGET

    _, box = lab_factory()
    source = box.source("core_target")["details"]
    identity = box.identity
    original = "eco.weight_version = self._weight_version"
    candidate = source["source"].replace(original, original + ' + "-candidate"')
    patch = CompoundPatch(
        (
            ScopedPatch(
                "core",
                PatchSpec(
                    "annotate",
                    "core_target",
                    identity.instance_id,
                    identity.generation,
                    source["source_hash"],
                    (CORE_TARGET,),
                    candidate,
                ),
            ),
        )
    )
    old = box.check("weight-versions", 5)["details"]
    assert old["output"]["weight_versions"] == [{"version": "parent", "start": 0, "end": 1}]
    assert box.install(patch)["code"] == "ok"
    new = box.check("weight-versions", 5)["details"]
    assert new["output"]["token_ids"] == old["output"]["token_ids"]
    assert new["output"]["weight_versions"] == [
        {"version": "parent-candidate", "start": 0, "end": 1},
    ]
    target = f"core_target:{CORE_TARGET}"
    assert new["participants"]["core"]["witnesses"][target]["hit"] is True
    assert (
        new["participants"]["core"]["witnesses"][target]["code_hash"]
        != old["participants"]["core"]["witnesses"][target]["code_hash"]
    )
    assert box.uninstall()["code"] == "ok"
    assert box.check("weight-versions", 5)["details"]["output"] == old["output"]
