"""Opt-in ordinary request cohort through the owned Ascend group."""

import asyncio
import sys
from dataclasses import replace
from threading import get_ident
from time import monotonic

from ...group_protocol import collect, group_receipt
from ...protocol import BoxError, fields, identifier
from .group_witness import _valid_spans, completion_payload, external_id

WORKLOAD = "qualify_admission"
PROMPTS = (
    "Complete the phrase with a city: the capital of France is",
    "Complete the phrase with a color: a ripe banana is",
    "Complete the phrase with a number: two plus three equals",
    "Complete the phrase with an animal: a pet that barks is a",
    "Complete the phrase with a direction: the sun rises in the",
    "Complete the phrase with a season: the coldest season is",
)
SIZE = len(PROMPTS)
ARM, QUEUED, FINISH = ("admission_arm", "admission_queued", "admission_finish")


def admission_request(command):
    return command.operation == "check" and command.payload.get("workload") == WORKLOAD


def external_ids(command):
    return tuple(f"{external_id(command)}-{slot}" for slot in range(SIZE))


def slot_for(command, request_id):
    if not isinstance(request_id, str):
        raise BoxError("in_doubt", "native request ID was not a string")
    prefix, sep, suffix = request_id.rpartition("-")
    ids = external_ids(command)
    if sep and prefix in ids and len(suffix) == 8 and suffix.isascii() and suffix.isalnum():
        return ids.index(prefix)
    raise BoxError("in_doubt", "native request ID was outside the qualification cohort")


def checked_ids(command, ids):
    if not isinstance(ids, list) or len(ids) != SIZE:
        raise BoxError("in_doubt", "qualification lost a request ID")
    if [slot_for(command, identifier(item)) for item in ids] != list(range(SIZE)):
        raise BoxError("in_doubt", "native cohort IDs disagree with their fixed slots")
    return ids


def _replies(command, members, data, stage):
    proofs = collect(command, members, data)
    if any(row["code"] != "ok" or row["details"].get("stage") != stage for row in proofs.values()):
        raise BoxError("in_doubt", "qualification lost a participant or lifecycle stage")
    return proofs


async def frontend_admission(frontend, command):
    """Queue ordinary API requests while the native scheduler is kept paused."""
    engine = frontend.engine
    if engine.get_num_unfinished_requests() or await engine.is_paused():
        raise BoxError("in_doubt", "qualification requires an initially idle frontend")
    arm = replace(command, phase="arm")
    await engine.pause_generation(mode="keep", clear_cache=False)
    _replies(arm, frontend.members, await frontend.utility(arm.wire(), action=ARM), ARM)
    collectors = []
    ids = external_ids(command)
    try:
        for issued, prompt in zip(ids, PROMPTS, strict=True):
            command.require_live()
            collectors.append(await engine.add_request(issued, prompt, frontend.params))
        internal_ids = checked_ids(command, [collector.request_id for collector in collectors])
        core = {key: member for key, member in frontend.members.items() if member.role == "core"}
        queued = _replies(
            arm,
            core,
            await frontend.utility(arm.wire(), {"ids": internal_ids}, action=QUEUED),
            QUEUED,
        )
        if next(iter(queued.values()))["details"] != {"stage": QUEUED, "ids": internal_ids}:
            raise BoxError("in_doubt", "EngineCore did not acknowledge the exact queued cohort")
        await engine.resume_generation()
        outputs = await asyncio.gather(
            *(
                _collect(collector, issued)
                for collector, issued in zip(collectors, ids, strict=True)
            )
        )
        await engine.pause_generation(mode="wait", clear_cache=False)
        if engine.get_num_unfinished_requests() or not await engine.is_paused():
            raise BoxError("in_doubt", "qualification could not prove its final drain")
        result = await frontend.utility(command.wire(), outputs, action=FINISH)
        rows = _replies(command, frontend.members, result, FINISH)
        _settled_admission(command, frontend.members, rows)
        await engine.resume_generation()
        if await engine.is_paused():
            raise BoxError("in_doubt", "qualification did not reopen its drained frontend")
        return result
    finally:
        for collector in collectors:
            collector.close()


async def _collect(collector, issued):
    result = await collector.get()
    while not result.finished:
        result = await collector.get()
    if result.request_id != issued or len(result.outputs) != 1:
        raise BoxError("in_doubt", "qualification received an unrelated completion")
    return completion_payload(result, collector.request_id)


class AdmissionWitness:
    """Observe actual scheduler returns or rank samples on the enrolled thread."""

    def __init__(self, owner, function, role):
        self.owner = owner
        self.code = function.__code__
        self.namespace = function.__globals__
        self.role = role
        self.command = None

    def arm(self, command):
        if self.command is not None:
            raise BoxError("in_doubt", "qualification witness is already armed")
        self.command = command
        self.previous = sys.getprofile()
        self.thread = get_ident()
        self.profile = self._profile
        self.admissions = []
        self.first_running = self.peak = 0
        self.seen = {}
        self.invalid = False
        sys.setprofile(self.profile)

    def _record(self, frame, event, value):
        if self.role == "core" and event == "return":
            running = [request.request_id for request in self.owner.running]
            new = [request.req_id for request in value.scheduled_new_reqs]
            if len(running) != len(set(running)):
                raise BoxError("in_doubt", "scheduler repeated a running request")
            for rid in set(running) | set(new):
                slot_for(self.command, rid)
            if new:
                if not self.admissions:
                    self.first_running = len(running)
                self.admissions.append(new)
            self.peak = max(self.peak, len(running))
        if self.role == "worker" and event == "call":
            ids = frame.f_locals["input_batch"].req_ids
            if len(ids) != len(set(ids)):
                raise BoxError("in_doubt", "rank repeated a sampled request")
            for rid in ids:
                slot_for(self.command, rid)
                self.seen[rid] = self.seen.get(rid, 0) + 1

    def _profile(self, frame, event, value):
        if (
            frame.f_code is self.code
            and frame.f_globals is self.namespace
            and frame.f_locals.get("self") is self.owner
        ):
            try:
                self._record(frame, event, value)
            except Exception:
                self.invalid = True
        if self.previous is not None:
            self.previous(frame, event, value)

    def finish(self, command, ids):
        if self.thread != get_ident() or sys.getprofile() is not self.profile:
            raise BoxError("in_doubt", "qualification lost its native execution thread")
        sys.setprofile(self.previous)
        armed, self.command = self.command, None
        if self.invalid or armed is None or replace(armed, phase=command.phase) != command:
            raise BoxError("in_doubt", "native qualification observed unrelated execution")
        if self.role == "core":
            admitted = [rid for batch in self.admissions for rid in batch]
            if admitted != ids:
                raise BoxError("in_doubt", "scheduler did not admit the exact queued cohort")
            return {
                "admissions": self.admissions,
                "first_running": self.first_running,
                "peak_running": self.peak,
            }
        if self.seen.keys() != set(ids):
            raise BoxError("in_doubt", "rank samples did not cover the complete cohort")
        return {"samples": self.seen}


def participant_admission(endpoint, witness, command, stage, output):
    command.require_live()
    if (
        command.expected != endpoint.identity
        or not admission_request(command)
        or command.payload["input"] is not None
        or endpoint._pending is not None
        or endpoint._prepare_attempt is not None
        or endpoint._member_proof() != endpoint.member
    ):
        raise BoxError("in_doubt", "qualification is outside the enrolled ready activation")
    if endpoint.member.role == "worker":
        endpoint._safe_point()
    endpoint._proof()
    proof = endpoint._view(endpoint.value)
    if stage == ARM and command.phase == "arm" and output is None:
        witness.arm(command)
        details = {}
    elif stage == FINISH and command.phase == "observe":
        details = witness.finish(command, output)
    else:
        raise BoxError("invalid_request", "unregistered qualification participant stage")
    return group_receipt(
        command, endpoint.member, "ok", {"stage": stage, "controlled_config": proof, **details}
    )


def verify_outputs(command, outputs):
    if not isinstance(outputs, list) or len(outputs) != SIZE:
        raise BoxError("in_doubt", "qualification lacks complete request outputs")
    ids = []
    for issued, received in zip(external_ids(command), outputs, strict=True):
        output = fields(
            received, {"external_id", "internal_id", "text", "token_ids", "weight_versions"}
        )
        if (
            output["external_id"] != issued
            or not isinstance(output["text"], str)
            or not isinstance(output["token_ids"], list)
            or not output["token_ids"]
            or any(type(token) is not int or token < 0 for token in output["token_ids"])
            or not _valid_spans(output["weight_versions"], len(output["token_ids"]))
        ):
            raise BoxError(
                "in_doubt", "qualification outputs differ from frozen request identities"
            )
        ids.append(output["internal_id"])
    return checked_ids(command, ids)


def core_admission(service, command, stage, output):
    endpoint, core = service.endpoint, service.core
    witness = service.admission
    if witness is None or service.witness.command is not None:
        raise BoxError("in_doubt", "qualification is outside the enrolled Core")
    if command.expected != endpoint.identity or not admission_request(command):
        raise BoxError("in_doubt", "qualification command has stale ownership")
    if stage == QUEUED:
        from vllm.v1.core.sched.interface import PauseState

        ids = checked_ids(command, fields(output, {"ids"})["ids"])
        if (
            witness.command != command
            or core.scheduler.pause_state is not PauseState.PAUSED_ALL
            or core.reject_new_requests
            or set(core.scheduler.requests) != set(ids)
            or [req.request_id for req in core.scheduler.waiting] != ids
            or core.scheduler.running
        ):
            raise BoxError("in_doubt", "native scheduler did not queue all requested cohort IDs")
        service.admission_ids = ids
        return [group_receipt(command, endpoint.member, "ok", {"stage": QUEUED, "ids": ids})]
    if stage == ARM:
        from vllm.v1.core.sched.interface import PauseState

        if (
            core.scheduler.pause_state is not PauseState.PAUSED_ALL
            or core.reject_new_requests
            or not core.is_running()
            or core.has_work()
        ):
            raise BoxError("in_doubt", "scheduler did not prove an empty keep pause")
        ids = None
        service.admission_ids = None
    else:
        service.state.snapshot()
        ids = verify_outputs(command, output)
        if ids != service.admission_ids:
            raise BoxError("in_doubt", "completed requests differ from the queued cohort")
    row = participant_admission(endpoint, witness, command, stage, ids)
    command.require_live()
    rows = core.collective_rpc(
        "inferrsi_box_admission",
        timeout=command.deadline - monotonic(),
        args=(command.wire(), stage, ids),
    )
    _replies(command, service.workers, rows, stage)
    if stage == FINISH:
        service.admission_ids = None
        return [
            group_receipt(
                command,
                endpoint.member,
                "ok",
                {
                    **collect(command, {"core": endpoint.member}, [row])["core"]["details"],
                    "queued_ids": ids,
                    "outputs": output,
                },
            ),
            *rows,
        ]
    return [row, *rows]


def _settled_admission(command, members, rows):
    core = next(row["details"] for key, row in rows.items() if members[key].role == "core")
    outputs = core.get("outputs")
    ids = verify_outputs(command, outputs)
    if core.get("queued_ids") != ids:
        raise BoxError("in_doubt", "qualification outputs do not match its queued request proof")
    cap = core["controlled_config"]["effective_value"]
    if type(cap) is not int or cap <= 0:
        raise BoxError("in_doubt", "qualification did not prove a positive cap")
    for key, row in rows.items():
        details = row["details"]
        if members[key].role == "worker":
            samples = details.get("samples")
            if (
                not isinstance(samples, dict)
                or samples.keys() != set(ids)
                or any(type(count) is not int or count <= 0 for count in samples.values())
            ):
                raise BoxError("in_doubt", "qualification rank did not sample every request")
    admissions = core.get("admissions")
    if (
        not isinstance(admissions, list)
        or not admissions
        or not all(isinstance(batch, list) and 1 <= len(batch) <= cap for batch in admissions)
        or any(rid not in ids for batch in admissions for rid in batch)
        or [rid for batch in admissions for rid in batch] != ids
        or type(core.get("first_running")) is not int
        or core["first_running"] != min(cap, SIZE)
        or len(admissions[0]) != core["first_running"]
        or type(core.get("peak_running")) is not int
        or core["peak_running"] != core["first_running"]
    ):
        raise BoxError(
            "in_doubt", "native scheduler did not prove the configured cap under backlog"
        )
    return cap, core


def controller_admission(box, command, cancellation):
    rows = box._phase(command, "observe", cancellation)
    if any(row["code"] != "ok" or row["details"].get("stage") != FINISH for row in rows.values()):
        raise BoxError("in_doubt", "qualification lacks a settled receipt from each role")
    for key, row in rows.items():
        box._verify_view(key, row["details"].get("controlled_config"), box._value)
    cap, core = _settled_admission(command, box._members, rows)
    return box._receipt(
        command,
        "ok",
        "observed",
        {
            "completed": True,
            "effective_value": cap,
            "request_count": SIZE,
            "first_running": core["first_running"],
            "peak_running": core["peak_running"],
            "outputs": core["outputs"],
            "participants": rows,
        },
    )
