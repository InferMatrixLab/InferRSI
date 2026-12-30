"""One search across two independent service sessions."""

import dataclasses
import uuid
from contextlib import contextmanager
from pathlib import Path

from ...executor.device_lease import LeaseError
from ...records.stream_pool.candidates import root_chains
from ...records.stream_pool.observation import root_id
from ...records.stream_pool.operations import operation, read_operation
from ...records.stream_pool.projection import fields
from ...records.stream_pool.receipts import content
from .. import (
    EvaluateSessionRound,
    FinalizeSession,
    RecoverSession,
    SessionStatus,
    WaitSession,
    bind_service_sessions,
    observe_service_records,
    unbind_service_sessions,
)
from .comparison import (
    choose,
    common_protocol,
    conditions,
    domain,
    freeze,
    live_protocol,
)
from .final_evidence import check_final_receipt, require
from .settlement import collect_settlement, multistage_candidates


def _available(status):
    return (status["state"] == "active" and not status["pending"]
            and status["remaining_search_seconds"] > 0)


def bound_lease_dir(record, directory):
    """Reuse the pool's resolved directory, including when the caller omits it."""
    require(not record or record["phase"] != "abandoned", "search_abandoned")
    if not record or "lease_dir" not in record:
        return directory
    bound = Path(record["lease_dir"])
    require(directory is None or directory.resolve() == bound,
            "--lease-dir conflicts with the bound lease directory")
    return bound


def round_identity(options):
    """Keep non-default request options alongside the original replay fields."""
    identity = {"candidate": str(options["candidate"]), "hypothesis": options["hypothesis"],
                "retry_of": options.get("retry_of")}
    extra = {}
    for field in dataclasses.fields(EvaluateSessionRound):
        key = field.name
        if key in identity or key in ("session", "dispatch_id", "defer_screening"):
            continue
        value = options.get(key, field.default)
        if value != field.default:
            extra[key] = str(value.absolute()) if isinstance(value, Path) else value
    return {**identity, "round_options": extra}


def _operation_identity(record, slot, identity):
    return {**identity, "search_id": record["search_id"], "slot_id": slot,
            "session_id": record["slots"][slot]}


def _check_replay(job, identity):
    if "round_options" not in job:
        identity = {k: v for k, v in identity.items() if k != "round_options"}
    require(fields(job, *identity) == identity, "conflicting_operation")


def _devices_changed(record, devices):
    return (record["phase"] != "closed" and record["comparison"]["status"] == "comparable"
            and content(record["plan"]["devices"]) != content(devices))


def check_replays(record, replays, devices):
    """Resolve explicit slots against the same bindings used at admission."""
    single = record["comparison"]["status"] == "INCONCLUSIVE" or _devices_changed(record, devices)
    declared = {}
    for key, identity in replays:
        job = record["operations"].get(key)
        if single or "slot_id" not in identity:
            if job is None:
                continue
            slot = job["slot_id"]
        else:
            slot = identity["slot_id"]
        require(slot in record["slots"] and declared.setdefault(key, slot) == slot,
                "conflicting_operation")
        if job is not None:
            _check_replay(job, _operation_identity(record, slot, identity))


class PairedSearch:
    """The host supplies the same typed Manager runner as the single-slot rehearsal."""

    def __init__(self, pool: Path, sessions: dict[str, Path], *, run):
        require(len(sessions) == 2, "expected_two_slots")
        self.pool = pool.absolute()
        self.sessions = {slot: path.resolve() for slot, path in sessions.items()}
        self.run = run

    @contextmanager
    def _operation(self, *, start=False, abandon=False, check_slots=()):
        with operation(self.pool, ()) as (chains, record, _, save):
            if record is None:
                require(start, "unknown_search")
                root_chains(self.pool, tuple(self.sessions.values()))
                slots = {s: root_id(root) for s, root in self.sessions.items()}
                record = {"roots": chains, "search_id": uuid.uuid4().hex, "slots": slots,
                          "phase": "binding", "operations": {}, "best": None, "final": None}
            require(record["slots"].keys() == self.sessions.keys(), "wrong_search")
            require(start or abandon or record["phase"] != "binding", "search_not_bound")
            require(abandon or record["phase"] != "abandoned", "search_abandoned")
            record.pop("dispatch", None)
            required = {job["slot_id"] for job in record["operations"].values()}
            for slot in required.union(check_slots):
                root = self.sessions[slot]
                require(root_id(root) == record["slots"][slot]
                        and ("sessions" not in record or root == Path(record["sessions"][slot])),
                        "wrong_session")
            yield record, save

    def start(self, *, devices, calibration=None, measure=None, lease_dir=None,
              recover_control=None, replays=()):
        """Bind both native histories before dispatch. Reopening cannot change the plan."""
        def check_bindings(record):
            directory = bound_lease_dir(record, lease_dir)
            if record and "comparison" in record:
                check_replays(record, replays, devices)
            return directory

        if lease_dir is not None:
            check_bindings(read_operation(self.pool))
        available = {s: root for s, root in self.sessions.items() if root.exists()}
        with self._operation(start=True, check_slots=available) as (record, save):
            lease_dir = check_bindings(record)
            if recover_control is not None:
                for session in available.values():
                    recover_control(session)
            if lease_dir is not None and "lease_dir" not in record:
                record["lease_dir"] = str(lease_dir.resolve())
                if "plan" in record:
                    save(record)
            if "plan" not in record:
                domains = {}
                exact = {}
                for slot, session in self.sessions.items():
                    try:
                        plan, state, summary, _ = observe_service_records(session)
                    except (OSError, ValueError, KeyError, RuntimeError):
                        # Native validation can reject an unavailable protocol before freeze.
                        if live_protocol(session):
                            raise
                        domains[slot] = {}
                        continue
                    require(not state["pending"] and not state["rounds"]
                            and not summary["final_attempts"], "search_already_started")
                    domains[slot] = domain(plan)
                    if plan["round_mode"] == "exact":
                        exact[slot] = plan["round_limit"]
                plan = freeze(self.sessions, domains, devices, calibration, measure=measure)
                record.update(plan=plan, comparison=fields(plan, "status", "fallback", "reason"),
                              exact=exact, devices=devices,
                              sessions={s: str(root) for s, root in self.sessions.items()})
                check_replays(record, replays, devices)
                save(record)
            if record["phase"] == "binding":
                for slot, session in self.sessions.items():
                    require(root_id(session) == record["slots"][slot], "wrong_session")
                bind_service_sessions(self.sessions.values(), record["search_id"],
                                      self.pool / "control/operation.json")
                record["phase"] = "open"
                save(record)
            if _devices_changed(record, devices):
                if not record["operations"]:
                    record["devices"] = devices
                record["comparison"] = {"status": "INCONCLUSIVE", "reason": "device_group_changed",
                                        "fallback": record["plan"]["order"][0]}
                save(record)
            return record

    def abandon(self):
        """Retire an unused search, including an interrupted initial binding."""
        with self._operation(abandon=True) as (record, save):
            require(not record["operations"], "search_already_started")
            for slot, session in self.sessions.items():
                require(root_id(session) == record["slots"][slot], "wrong_session")
            # A restart may finish releasing sessions but must never dispatch from this pool.
            record["phase"] = "abandoned"
            save(record)
            unbind_service_sessions(self.sessions.values(), record["search_id"],
                                    self.pool / "control/operation.json")

    def _dispatch(self, record, save, request, service_devices):
        dispatch = {"session": str(request.session), "action": request.action,
                    "dispatch_id": request.dispatch_id}
        if service_devices:
            dispatch["service_devices"] = list(service_devices)
        if request.action == "final":
            dispatch["target"] = record["best"]
        else:
            dispatch["excluded_snapshots"] = [
                job["snapshot_id"] for job in record["operations"].values()
                if "snapshot_id" in job and job.get("verdict") != "INCONCLUSIVE"
            ]
        save({**record, "dispatch": dispatch})
        try:
            return self.run(request)
        finally:
            save(record)

    def _status(self, slot):
        root = self.sessions[slot]
        status = self.run(SessionStatus(session=root))
        require(status["session"] == str(root), "wrong_session")
        return status

    def round_slots(self, record):
        """Order new rounds by native usage, breaking ties in the frozen slot order."""
        order = record["plan"]["order"]
        if record["comparison"]["status"] == "INCONCLUSIVE":
            yield from order
            return
        rounds = {}
        for slot in order:
            status = self._status(slot)
            if _available(status) and status["completed_rounds"] < status["round_limit"]:
                rounds[slot] = status["allocated_rounds"]
        yield from sorted(rounds, key=rounds.__getitem__)

    def _bind(self, record, job, status):
        row = status["pending"] or status["latest_observation"]
        require(row and row["kind"] == "round" and row["hypothesis"] == job["hypothesis"]
                and status["session"] == str(self.sessions[job["slot_id"]])
                and row.get("dispatch_id") == job["dispatch_id"]
                and row["reference_epoch"] == job["reference_epoch"]
                and row.get("retry_of") == job["retry_of"]
                and not any(other.get("attempt_id") == row["attempt_id"]
                            and other["slot_id"] == job["slot_id"]
                            for other in record["operations"].values()), "unbound_round")
        job.update(fields(row, "attempt_id", "revision", "round_number"))
        if (status["pending"] or row["attempt_id"] in status["accepted_attempt_ids"]
                or row["assessment"]["verdict"] == "FAIL" and row["execution"].get("measurements")):
            require(row.get("snapshot_id"), "missing_candidate_snapshot")
            job["snapshot_id"] = row["snapshot_id"]

    def _bound(self, record, save, job):
        if "attempt_id" not in job:
            self._bind(record, job, self._status(job["slot_id"]))
            save(record)
        return job

    def _fallback_slots(self, record):
        used = {job["slot_id"] for job in record["operations"].values()}
        if used:
            yield next(s for s in record["plan"]["order"] if s in used)
            return
        preferred = record["comparison"].get("fallback")
        for slot in sorted(record["plan"]["order"], key=lambda s: s != preferred):
            if "local" in record["plan"] and not record["plan"]["local"][slot]:
                continue
            try:
                if (root_id(self.sessions[slot]) != record["slots"][slot]
                        or not live_protocol(self.sessions[slot])):
                    continue
                status = self._status(slot)
            except (OSError, ValueError):
                continue
            if _available(status):
                yield slot

    def _fallback_slot(self, record, acquire=None):
        for slot in self._fallback_slots(record):
            if acquire:
                try:
                    acquire(slot)
                except LeaseError:
                    continue
            return slot
        if acquire:
            raise LeaseError("No available fallback slot")
        return None

    def submit(self, slot: str, operation_id: str, *, acquire=None, **options):
        """Reserve before calling the session. Lost replies are resolved from its history."""
        with self._operation() as (record, save):
            jobs = record["operations"]
            require(record["phase"] == "open" or operation_id in jobs, "search_closed")
            single = record["comparison"]["status"] == "INCONCLUSIVE"
            if single and acquire:
                slot = (jobs[operation_id]["slot_id"] if operation_id in jobs
                        else self._fallback_slot(record, acquire))
            root = self.sessions[slot]
            request = EvaluateSessionRound(session=root, dispatch_id=uuid.uuid4().hex, **options)
            identity = _operation_identity(record, slot, round_identity(options))
            if operation_id in jobs:
                job = jobs[operation_id]
                _check_replay(job, identity)
                return self._bound(record, save, job)
            if single:
                require(acquire or self._fallback_slot(record) == slot, "single_slot_fallback")
                record["comparison"]["fallback"] = slot
            require(root_id(root) == record["slots"][slot], "wrong_session")
            require(all("attempt_id" in j for j in jobs.values()), "unresolved_submission")
            status = self._status(slot)
            require(not status["pending"] and not status["final_attempts"], "session_busy")
            service_devices = acquire(slot) if acquire else None
            job = jobs[operation_id] = {**identity, "reference_epoch": status["reference_epoch"],
                                        "dispatch_id": request.dispatch_id}
            try:
                reply = self._dispatch(record, save, request, service_devices)
            except (OSError, ValueError) as exc:
                if isinstance(exc, OSError) and not request.defer_screening:
                    raise
                reply = self._status(slot)
                if (reply["pending"] is None
                        and (status["latest_observation"] or {}).get("attempt_id")
                        and all(reply.get(key) == status[key] for key in (
                            "latest_observation", "allocated_rounds", "reference_epoch",
                            "final_attempts", "state",
                        ))):
                    del jobs[operation_id]
                    save(record)
                    raise
                if (isinstance(exc, ValueError)
                        or (reply["pending"] or {}).get("dispatch_id") != request.dispatch_id):
                    raise
            self._bind(record, job, reply)
            save(record)
            return job

    def outstanding(self, record):
        """Release the journal lock before handing work to the driver."""
        for key, job in record["operations"].items():
            if "verdict" in job:
                continue
            if "attempt_id" not in job:
                with self._operation() as (current, save):
                    job = self._bound(current, save, current["operations"][key])
            yield key, job

    def resume_round(self, job, devices):
        slot = job["slot_id"]
        pending = self._status(slot)["pending"]
        if pending and pending["attempt_id"] == job["attempt_id"]:
            require(pending["dispatch_id"] == job["dispatch_id"]
                    and pending["snapshot_id"] == job["snapshot_id"]
                    and pending.get("service_devices") == list(devices), "unbound_round")
            self.run(RecoverSession(session=self.sessions[slot]))

    def record_result(self, operation_id):
        with self._operation() as (record, save):
            job = record["operations"][operation_id]
            if "verdict" not in job:
                self._wait(job)
                save(record)
            return record

    def _wait(self, job):
        slot = job["slot_id"]
        attempt = job["attempt_id"]
        result = self.run(WaitSession(session=self.sessions[slot], attempt=attempt))
        require(result.get("authoritative") and result.get("reached") == "settled"
                and result["session"] == str(self.sessions[slot])
                and result["attempt_id"] == attempt
                and result["round_number"] == job["round_number"]
                and result.get("verdict") is not None, "round_pending")
        if job["revision"] is None:
            job["revision"] = result["observation"]["revision"]
        job["verdict"] = result["verdict"]
        measurements = result["observation"]["execution"].get("measurements")
        if measurements:
            job.update(fields(measurements, "values"))
        elif job["verdict"] == "FAIL":
            job.pop("snapshot_id", None)

    def _select(self, record):
        candidates = {}
        snapshots = set()
        plan = record["plan"]
        for slot, session in self.sessions.items():
            jobs = {j["attempt_id"]: j for j in record["operations"].values()
                    if j["slot_id"] == slot}
            if not jobs:
                continue
            index = collect_settlement(session)
            require(index["status"] == "observed"
                    and index["session_id"] == record["slots"][slot], "session_unsettled")
            rounds = {r["attempt_id"]: r for r in index["records"] if r["kind"] == "round"}
            require(rounds.keys() == jobs.keys()
                    and not any(r["kind"] == "final" for r in index["records"]), "foreign_attempt")
            for attempt, row in rounds.items():
                job = jobs[attempt]
                keys = ("revision", "round_number", "reference_epoch", "dispatch_id")
                require(job["search_id"] == record["search_id"]
                        and job["session_id"] == index["session_id"]
                        and fields(row, *keys) == fields(job, *keys)
                        and row["assessment"]["verdict"] == job["verdict"], "changed_round")
            rows = list(multistage_candidates(session, index))
            for row in rows:
                job = jobs[row["attempt_id"]]
                snapshot = row.get("snapshot_id")
                require(snapshot and snapshot == job.get("snapshot_id"), "changed_snapshot")
                require(snapshot not in snapshots, "snapshot_already_measured")
                snapshots.add(snapshot)
                job.setdefault("values", row["values"])
            if not rows:
                continue
            require(index["best"] is not None, "target_changed")
            candidates[slot] = [
                {"slot_id": slot, "search_id": record["search_id"],
                 "holder_attempt_id": index["best"]["attempt_id"], **row} for row in rows
            ]
            if plan["status"] == "comparable":
                scope = plan["domain"]
                current = conditions(index["best"]["conditions"])
                if (index["protocol_id"] != scope["protocol_id"]
                        or content(current) != content(scope["conditions"])):
                    record["comparison"] = {
                        "status": "INCONCLUSIVE", "reason": "conditions_changed",
                        "fallback": plan["order"][0],
                    }
        # A native retry can retain a repaired protocol after calibration.
        if record["comparison"]["status"] == "comparable" and not common_protocol(self.sessions):
            record["comparison"] = {"status": "INCONCLUSIVE", "reason": "protocol_changed",
                                    "fallback": plan["order"][0]}
        if record["comparison"]["status"] == "INCONCLUSIVE" and record["operations"]:
            record["comparison"]["fallback"] = self._fallback_slot(record)
        return choose({**plan, **record["comparison"]}, candidates, record["best"])

    def settle(self, *, end_search=False):
        """Close submissions before draining the last batch. No settlement invokes Final."""
        with self._operation() as (record, save):
            if record["phase"] == "closed":
                return record
            if end_search:
                record["phase"] = "draining"
                save(record)
            for job in record["operations"].values():
                if "verdict" not in job:
                    self._wait(self._bound(record, save, job))
                    save(record)
            record["best"] = self._select(record)
            record["settled_operations"] = list(record["operations"])
            if record["phase"] == "draining":
                for slot, limit in record["exact"].items():
                    if (record["comparison"]["status"] == "INCONCLUSIVE"
                            and slot != record["comparison"]["fallback"]):
                        continue
                    if self._status(slot)["completed_rounds"] < limit:
                        record["phase"] = "open"
                        save(record)
                        raise ValueError("incomplete_round_policy")
                best = record["best"]
                if not best:
                    record["final"] = {"status": "skipped", "reason": "no_candidate"}
                elif best["attempt_id"] != best["holder_attempt_id"]:
                    # Final rechecks the native best's references even when another round wins.
                    reason = self._status(best["slot_id"])["final_block_reason"]
                    require(reason != "unverifiable_selected_attempt_binding", "final_blocked")
                record["phase"] = "closed"
            save(record)
            return record

    def finalize(self, slot: str, *, acquire=None):
        """Consume the search right before calling the winning session, even on reply loss."""
        with self._operation() as (record, save):
            require(record["phase"] == "closed", "search_not_drained")
            target = record["best"]
            if not target:
                return record["final"]
            require(target["slot_id"] == slot, "not_search_winner")
            if record["final"] is None:
                require(self._select(record) == target, "target_changed")
                before = self._status(slot)
                require(before["can_finalize"] and not before["final_attempts"] and before["best"]
                        and before["best"]["attempt_id"] == target["holder_attempt_id"]
                        and target["attempt_id"] in before["accepted_attempt_ids"], "final_blocked")
                service_devices = acquire(slot) if acquire else None
                dispatch_id = uuid.uuid4().hex
                reason = "Complete the paired search"
                record["final"] = {"status": "reserved", "dispatch_id": dispatch_id,
                                   "request_reason": reason, "slot_id": slot,
                                   "source_attempt_id": target["attempt_id"]}
                request = FinalizeSession(session=self.sessions[slot], reason=reason,
                                          dispatch_id=dispatch_id)
                self._dispatch(record, save, request, service_devices)
            final = record["final"]
            status = self._status(slot)
            row = self._final_row(final, target, status)
            if status["pending"] and acquire:
                require(row.get("service_devices") == list(acquire(slot)), "final_mismatch")
                self.run(RecoverSession(session=self.sessions[slot]))
                status = self._status(slot)
                row = self._final_row(final, target, status)
            if row and not status["pending"]:
                receipt, = status["final_attempts"]
                check_final_receipt(status, row, receipt)
                require(receipt["attempt_id"] == row["attempt_id"]
                        and (final["status"] != "settled" or fields(final, *receipt) == receipt),
                        "changed_final_receipt")
                final.update(receipt, status="settled")
            save(record)
            return final

    @staticmethod
    def _final_row(final, target, status):
        row = status["final"] or status["pending"]
        require(final["status"] != "settled" or not status["pending"],
                "changed_final_receipt")
        if not row:
            require(not status["final_attempts"] and "attempt_id" not in final,
                    "attempt_disappeared")
            return None
        require(row.get("hypothesis") == final["request_reason"]
                and row.get("dispatch_id") == final["dispatch_id"]
                and row.get("source_attempt_id") == target["attempt_id"],
                "unbound_final_attempt")
        require(row["kind"] == "final" and row["revision"] == target["revision"]
                and row["candidate_id"] == target["candidate_id"]
                and row["reference_epoch"] == target["reference_epoch"]
                and row["protocol_path"] == target["protocol_path"]
                and final.setdefault("attempt_id", row["attempt_id"]) == row["attempt_id"],
                "final_mismatch")
        return row
